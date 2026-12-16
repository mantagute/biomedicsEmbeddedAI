"""
connectors/biomlp_connector.py
------------------------------
Plugin 3 do Microkernel (Camada `connectors/`): BioMLPRegressor (Dual-Stream EDC/FDS).

Viés Indutivo Biomédico (Checkpoint 1 — Separação Anatômica Agonista/Antagonista):
- Em vez de misturar todos os 384 atributos na primeira camada densa, a entrada
  é particionada fisicamente em dois ramos paralelos:
    * Ramo Extensor (`EDC`, canais 0..63 x [RMS, MAV, WL] = 192 features)
    * Ramo Flexor (`FDS`, canais 64..127 x [RMS, MAV, WL] = 192 features)
- Cada ramo passa por um codificador denso dedicado (`Dense(64) -> BN -> ReLU -> Dropout`),
  preservando a identidade espacial dos eletrodos (sem `GlobalAveragePooling2D`).
- Os dois ramos são fundidos (`Concat(128) -> Dense(64) -> BN -> ReLU`) antes da
  cabeça linear `Dense(5)` adaptável via Ridge ou Adam.

Benefício de Hardware (FPGA):
- Mantém 100% camadas `Dense -> BN -> ReLU` (sem `Conv2D` ou `Lambda`), reduzindo
  em ~43% o número de parâmetros da primeira camada frente à `DeepMLP(128-64)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import Ridge
import tensorflow as tf
from tensorflow.keras import Model, callbacks, layers, optimizers

from emg_loso.config import CHANNELS_PER_GRID, N_DOFS, N_EMG_CHANNELS

N_FEATURES_PER_MUSCLE = 3 * CHANNELS_PER_GRID  # 192 (RMS + MAV + WL por matriz 8x8)


def split_edc_fds_features(
    x_flat: np.ndarray,
    n_features_per_muscle: int = N_FEATURES_PER_MUSCLE,
    n_descriptors: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Particiona `(N, 2 * F * K)` em `(x_edc, x_fds)`, cada um com shape `(N, F * K)`.

    Suporta tanto `TD_CLASSIC_384` (`n_features_per_muscle=192`, 64 eletrodos/músculo)
    quanto `MLD_BFM_96` (`n_features_per_muscle=48`, 16 blocos 2x2/músculo).
    """
    block_dim = 2 * n_features_per_muscle
    if n_features_per_muscle <= 0 or (n_features_per_muscle % n_descriptors) != 0:
        raise ValueError(
            f"n_features_per_muscle={n_features_per_muscle} deve ser múltiplo de {n_descriptors}."
        )
    if x_flat.ndim != 2 or x_flat.shape[1] == 0 or (x_flat.shape[1] % block_dim) != 0:
        raise ValueError(
            f"Esperado array 2D com múltiplo de {block_dim} colunas; recebido {x_flat.shape}."
        )
    units_per_muscle = n_features_per_muscle // n_descriptors
    n_blocks = x_flat.shape[1] // block_dim
    edc_parts = []
    fds_parts = []
    for k in range(n_blocks):
        off = k * block_dim
        for d in range(n_descriptors):
            d_off = off + d * (2 * units_per_muscle)
            edc_parts.append(x_flat[:, d_off : d_off + units_per_muscle])
            fds_parts.append(x_flat[:, d_off + units_per_muscle : d_off + 2 * units_per_muscle])
    return np.concatenate(edc_parts, axis=1), np.concatenate(fds_parts, axis=1)


def assemble_lagged_batch(
    x_base: np.ndarray, lag_idx: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Monta `[x(t), x(t-d1), x(t-d2), ...]` apenas para o lote `rows`."""
    parts = [x_base[rows]]
    for k in range(lag_idx.shape[1]):
        parts.append(x_base[lag_idx[rows, k]])
    return np.concatenate(parts, axis=1)


class TemporalBioMlpSequence(tf.keras.utils.Sequence):
    """Gerador de lotes sob demanda para BioMLP-Temporal (~4,7 MB/lote em vez de 15,5 GB)."""

    def __init__(
        self,
        x_base: np.ndarray,
        lag_idx: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        batch_size: int,
        shuffle: bool,
        seed: int,
        n_features_per_muscle: int = N_FEATURES_PER_MUSCLE,
    ) -> None:
        super().__init__()
        self.x_base = x_base
        self.lag_idx = lag_idx
        self.y = y
        self.indices = indices.copy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.n_features_per_muscle = n_features_per_muscle  

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, idx: int) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        start = idx * self.batch_size
        b = self.indices[start : start + self.batch_size]
        x_cat = assemble_lagged_batch(self.x_base, self.lag_idx, b)
        x_edc, x_fds = split_edc_fds_features(x_cat, self.n_features_per_muscle) 
        return (x_edc, x_fds), self.y[b]

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


@dataclass(frozen=True, slots=True)
class BioMlpConfig:
    """Hiperparâmetros do plugin `BioMLPRegressor` (Dual-Stream EDC/FDS)."""

    n_temporal_blocks: int = 1
    n_features_per_muscle: int = N_FEATURES_PER_MUSCLE 
    branch_units: int = 64
    fusion_units: int = 64
    dropout_rate: float = 0.2
    epochs: int = 25
    batch_size: int = 1024
    learning_rate: float = 1e-3
    validation_split: float = 0.1
    early_stopping_patience: int = 5
    adaptation_mode: Literal["ridge", "adam"] = "ridge"
    ridge_alpha: float = 10.0
    calib_epochs: int = 10
    calib_lr: float = 1e-3
    seed: int = 42


class _DualStreamBatchSequence(tf.keras.utils.Sequence):
    """Gerador de lotes sob demanda `((B, 192), (B, 192))` sem duplicar RAM."""

    def __init__(
        self,
        x_flat: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        batch_size: int,
        shuffle: bool,
        seed: int,
        n_features_per_muscle: int = N_FEATURES_PER_MUSCLE,
    ) -> None:
        super().__init__()
        self.x_flat = x_flat
        self.y = y
        self.indices = indices.copy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.n_features_per_muscle = n_features_per_muscle 

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, idx: int) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        start = idx * self.batch_size
        batch_idx = self.indices[start : start + self.batch_size]
        x_edc, x_fds = split_edc_fds_features(
            self.x_flat[batch_idx], self.n_features_per_muscle 
        )
        return (x_edc, x_fds), self.y[batch_idx]

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


class BioMLPRegressor:
    """Implementação de `AdaptableRegressorPort` com Dual-Stream anatômico EDC/FDS."""

    def __init__(self, cfg: BioMlpConfig = BioMlpConfig()) -> None:
        self.cfg = cfg
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(cfg.seed)
        self.model, self.backbone, self.head = self._build_model()

    @property
    def name(self) -> str:
        return (
            f"BioMLP-DualStream(b{self.cfg.branch_units}-f{self.cfg.fusion_units}, "
            f"adapt={self.cfg.adaptation_mode})"
        )

    def _build_model(self) -> tuple[Model, Model, layers.Dense]:
        branch_in_dim = self.cfg.n_features_per_muscle * self.cfg.n_temporal_blocks 
        edc_in = layers.Input(shape=(branch_in_dim,), name="edc_in")
        fds_in = layers.Input(shape=(branch_in_dim,), name="fds_in")

        # Ramo 1: Extensor Digitorum Communis (EDC)
        e = layers.Dense(self.cfg.branch_units, use_bias=False, name="edc_fc1")(edc_in)
        e = layers.BatchNormalization(name="edc_bn1")(e)
        e = layers.Activation("relu", name="edc_relu1")(e)
        if self.cfg.dropout_rate > 0.0:
            e = layers.Dropout(self.cfg.dropout_rate, name="edc_drop1")(e)

        # Ramo 2: Flexor Digitorum Superficialis (FDS)
        f = layers.Dense(self.cfg.branch_units, use_bias=False, name="fds_fc1")(fds_in)
        f = layers.BatchNormalization(name="fds_bn1")(f)
        f = layers.Activation("relu", name="fds_relu1")(f)
        if self.cfg.dropout_rate > 0.0:
            f = layers.Dropout(self.cfg.dropout_rate, name="fds_drop1")(f)

        # Fusão Agonista-Antagonista
        merged = layers.Concatenate(name="agonist_antagonist_concat")([e, f])
        z = layers.Dense(self.cfg.fusion_units, use_bias=False, name="fusion_fc")(merged)
        z = layers.BatchNormalization(name="fusion_bn")(z)
        z = layers.Activation("relu", name="fusion_relu")(z)

        backbone = Model(inputs=[edc_in, fds_in], outputs=z, name="biomlp_backbone")
        head = layers.Dense(N_DOFS, activation="linear", name="regression_head")
        outputs = head(z)
        full_model = Model(inputs=[edc_in, fds_in], outputs=outputs, name="biomlp_regressor")
        return full_model, backbone, head

    def fit_backbone(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        """Treina os dois ramos anatômicos + fusão + cabeça inicial."""
        self.backbone.trainable = True
        self.head.trainable = True

        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.cfg.learning_rate),
            loss="mse",
        )

        n_samples = len(x_train)
        all_idx = np.arange(n_samples)
        cb_list: list[callbacks.Callback] = []
        val_seq = None

        if self.cfg.validation_split > 0.0 and n_samples > 100:
            rng = np.random.default_rng(self.cfg.seed)
            perm = rng.permutation(n_samples)
            n_val = max(1, int(n_samples * self.cfg.validation_split))
            val_idx, train_idx = perm[:n_val], perm[n_val:]
            val_seq = _DualStreamBatchSequence(
                x_train, y_train, val_idx, batch_size=1024, shuffle=False, seed=self.cfg.seed,
                n_features_per_muscle=self.cfg.n_features_per_muscle,  
            )
            cb_list.append(
                callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.cfg.early_stopping_patience,
                    restore_best_weights=True,
                )
            )
        else:
            train_idx = all_idx

        train_seq = _DualStreamBatchSequence(
            x_train,
            y_train,
            train_idx,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            seed=self.cfg.seed,
            n_features_per_muscle=self.cfg.n_features_per_muscle,
        )

        self.model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=self.cfg.epochs,
            callbacks=cb_list,
            verbose=0,
        )

    def fit_backbone_lagged(
        self,
        x_base: np.ndarray,
        lag_idx: np.ndarray,
        y_train: np.ndarray,
    ) -> None:
        """Treina o backbone com montagem causal de lags sob demanda (anti-OOM)."""
        self.backbone.trainable = True
        self.head.trainable = True

        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.cfg.learning_rate),
            loss="mse",
        )

        n_samples = len(x_base)
        all_idx = np.arange(n_samples)
        cb_list: list[callbacks.Callback] = []
        val_seq = None

        if self.cfg.validation_split > 0.0 and n_samples > 100:
            rng = np.random.default_rng(self.cfg.seed)
            perm = rng.permutation(n_samples)
            n_val = max(1, int(n_samples * self.cfg.validation_split))
            val_idx, train_idx = perm[:n_val], perm[n_val:]
            val_seq = TemporalBioMlpSequence(
                x_base, lag_idx, y_train, val_idx, batch_size=1024, shuffle=False, seed=self.cfg.seed,
                n_features_per_muscle=self.cfg.n_features_per_muscle,
            )
            cb_list.append(
                callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.cfg.early_stopping_patience,
                    restore_best_weights=True,
                )
            )
        else:
            train_idx = all_idx

        train_seq = TemporalBioMlpSequence(
            x_base,
            lag_idx,
            y_train,
            train_idx,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            seed=self.cfg.seed,
            n_features_per_muscle=self.cfg.n_features_per_muscle,
        )
        self.model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=self.cfg.epochs,
            callbacks=cb_list,
            verbose=0,
        )

    def predict(self, x_eval: np.ndarray) -> np.ndarray:
        """Executa inferência em lote retornando `(N, 5)` em `float32`."""
        x_edc, x_fds = split_edc_fds_features(x_eval, self.cfg.n_features_per_muscle)
        preds = self.model.predict((x_edc, x_fds), batch_size=1024, verbose=0)
        return np.asarray(preds, dtype=np.float32)

    def adapt_head(self, x_calib: np.ndarray, y_calib: np.ndarray) -> None:
        """Congela `f_θ` e recalibra apenas a camada linear `regression_head`."""
        x_edc, x_fds = split_edc_fds_features(x_calib, self.cfg.n_features_per_muscle) 
        self.backbone.trainable = False

        if self.cfg.adaptation_mode == "ridge":
            latent = self.backbone.predict((x_edc, x_fds), batch_size=1024, verbose=0)
            ridge = Ridge(alpha=self.cfg.ridge_alpha)
            ridge.fit(latent, y_calib)
            w_kernel = ridge.coef_.T.astype(np.float32)
            b_bias = ridge.intercept_.astype(np.float32)
            self.head.set_weights([w_kernel, b_bias])
            return

        if self.cfg.adaptation_mode == "adam":
            self.head.trainable = True
            self.model.compile(
                optimizer=optimizers.Adam(learning_rate=self.cfg.calib_lr),
                loss="mse",
            )
            self.model.fit(
                (x_edc, x_fds),
                y_calib,
                epochs=self.cfg.calib_epochs,
                batch_size=self.cfg.batch_size,
                shuffle=True,
                verbose=0,
            )
            return

        raise ValueError(f"Unknown adaptation_mode: {self.cfg.adaptation_mode}")
