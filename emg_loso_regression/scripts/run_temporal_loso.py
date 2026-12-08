"""
scripts/run_temporal_loso.py
----------------------------
Runner oficial da Etapa 4 (LOSO 21 sujeitos) para os modelos com Viés Temporal Causal:
  - `ridge_temporal`:  RidgeRegressor + Lags(50ms, 100ms) + OutEMA(0.25) [5.765 params]
  - `biomlp_temporal`: BioMLP Dual-Stream(b24-f64) + Lags(50ms, 100ms) + OutEMA(0.25) [31.493 params]

Otimização de Memória (16 GB RAM) & Isomorfismo FPGA:
- Padroniza os 384 canais uma única vez em `float32` in-place (5,16 GB), exatamente como
  na FPGA (onde o vetor padronizado entra no shift-register circular de 10 frames em BRAM).
- Os lags causais `[x(t), x(t-5), x(t-10)]` são montados sob demanda por lote a partir de
  `compute_causal_lag_indices` (~26 MB), evitando alocar 15,5 GB em RAM.
- Cada fold roda em subprocesso isolado com checkpoint atômico JSON.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge
import tensorflow as tf
from tensorflow.keras import callbacks, optimizers

from emg_loso.config import TEST_REPS
from emg_loso.connectors.biomlp_connector import (
    BioMLPRegressor,
    BioMlpConfig,
    split_edc_fds_features,
)
from emg_loso.controllers.loso_controller import (
    FeatureStandardizer,
    FoldEvaluationResult,
    LosoSummaryResult,
)
from emg_loso.controllers.metrics import compute_regression_metrics
from emg_loso.domain.entities import FoldPartition
from emg_loso.domain.signal.temporal import (
    apply_causal_ema,
    compute_causal_lag_indices,
)
from emg_loso.repositories import NpzSubjectCacheRepository

# Reutiliza os serializadores/exportadores oficiais de run_loso_benchmark.py
from run_loso_benchmark import (  # type: ignore[import-not-found]
    export_results,
    load_fold_checkpoint,
    save_fold_checkpoint,
)


def _assemble_lagged_batch(
    x_base: np.ndarray, lag_idx: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Monta `[x(t), x(t-d1), x(t-d2), ...]` apenas para o lote `rows`."""
    parts = [x_base[rows]]
    for k in range(lag_idx.shape[1]):
        parts.append(x_base[lag_idx[rows, k]])
    return np.concatenate(parts, axis=1)


class _TemporalBioMlpSequence(tf.keras.utils.Sequence):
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
    ) -> None:
        super().__init__()
        self.x_base = x_base
        self.lag_idx = lag_idx
        self.y = y
        self.indices = indices.copy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, idx: int) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        start = idx * self.batch_size
        b = self.indices[start : start + self.batch_size]
        x_cat = _assemble_lagged_batch(self.x_base, self.lag_idx, b)
        x_edc, x_fds = split_edc_fds_features(x_cat)
        return (x_edc, x_fds), self.y[b]

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


def _fit_ridge_temporal_chunked(
    x_base: np.ndarray,
    lag_idx: np.ndarray,
    y: np.ndarray,
    alpha: float,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Equações normais em blocos para Ridge com lags causais (< 250 MB RAM extra)."""
    n_rows = len(x_base)
    n_feat = x_base.shape[1] * (1 + lag_idx.shape[1])
    n_out = y.shape[1]

    sum_x = np.zeros(n_feat, dtype=np.float64)
    sum_y = np.zeros(n_out, dtype=np.float64)
    for s in range(0, n_rows, chunk_size):
        rows = np.arange(s, min(s + chunk_size, n_rows))
        xb = _assemble_lagged_batch(x_base, lag_idx, rows).astype(np.float64, copy=False)
        sum_x += xb.sum(axis=0)
        sum_y += y[rows].astype(np.float64, copy=False).sum(axis=0)
    x_mean = sum_x / n_rows
    y_mean = sum_y / n_rows

    xtx = np.zeros((n_feat, n_feat), dtype=np.float64)
    xty = np.zeros((n_feat, n_out), dtype=np.float64)
    for s in range(0, n_rows, chunk_size):
        rows = np.arange(s, min(s + chunk_size, n_rows))
        xb = _assemble_lagged_batch(x_base, lag_idx, rows).astype(np.float64, copy=False) - x_mean
        yb = y[rows].astype(np.float64, copy=False) - y_mean
        xtx += xb.T @ xb
        xty += xb.T @ yb

    xtx.flat[:: n_feat + 1] += alpha
    w = np.linalg.solve(xtx, xty)
    return w.astype(np.float32), (y_mean - x_mean @ w).astype(np.float32)


def _run_temporal_fold(
    repo: NpzSubjectCacheRepository,
    partition: FoldPartition,
    model_key: str,
    lags: tuple[int, ...],
    output_ema_alpha: float,
    epochs: int,
    batch_size: int,
    branch_units: int,
    fusion_units: int,
    ridge_alpha: float,
    per_subject_norm: bool = False,
) -> FoldEvaluationResult:
    # 1. Carregar 20 sujeitos em alocação única (384 cols = 5,16 GB) + lag_idx (26 MB)
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    lag_list: list[np.ndarray] = []
    total_rows = 0
    for src in partition.source_subjects:
        ds = repo.load_subject(src)
        mask = np.isfinite(ds.x_flat).all(axis=1) & np.isfinite(ds.y_angles).all(axis=1)
        xb = ds.x_flat[mask].copy() if per_subject_norm else ds.x_flat[mask]
        yb = ds.y_angles[mask]
        l_idx = compute_causal_lag_indices(
            ds.task_ids[mask], ds.rep_ids[mask], ds.freq_codes[mask], lags=lags
        )
        if per_subject_norm:
            FeatureStandardizer().fit_transform(xb, inplace=True)
        x_list.append(xb)
        y_list.append(yb)
        lag_list.append(l_idx)
        total_rows += len(xb)

    x_train = np.empty((total_rows, 384), dtype=np.float32)
    y_train = np.empty((total_rows, 5), dtype=np.float32)
    lag_train = np.empty((total_rows, len(lags)), dtype=np.int32)
    off = 0
    while x_list:
        xb, yb, lb = x_list.pop(0), y_list.pop(0), lag_list.pop(0)
        n = len(xb)
        x_train[off : off + n] = xb
        y_train[off : off + n] = yb
        lag_train[off : off + n] = lb + off
        off += n
        del xb, yb, lb

    # 2. Sujeito alvo (calibração rep0+1 vs teste rep2)
    tds = repo.load_subject(partition.target_subject)
    cal_mask = (~np.isin(tds.rep_ids, TEST_REPS)) & np.isfinite(tds.x_flat).all(axis=1) & np.isfinite(tds.y_angles).all(axis=1)
    tst_mask = np.isin(tds.rep_ids, TEST_REPS) & np.isfinite(tds.x_flat).all(axis=1) & np.isfinite(tds.y_angles).all(axis=1)

    x_cal, y_cal = tds.x_flat[cal_mask], tds.y_angles[cal_mask]
    lag_cal = compute_causal_lag_indices(
        tds.task_ids[cal_mask], tds.rep_ids[cal_mask], tds.freq_codes[cal_mask], lags=lags
    )
    x_tst, y_tst = tds.x_flat[tst_mask], tds.y_angles[tst_mask]
    t_tst, r_tst, f_tst = tds.task_ids[tst_mask], tds.rep_ids[tst_mask], tds.freq_codes[tst_mask]
    lag_tst = compute_causal_lag_indices(t_tst, r_tst, f_tst, lags=lags)

    # 3. Padronização Z-score: Global (apenas treino) vs. Per-Subject + UDA (EMG alvo sem rótulos)
    if per_subject_norm:
        scaler = FeatureStandardizer().fit(x_cal)
    else:
        scaler = FeatureStandardizer()
        scaler.fit_transform(x_train, inplace=True)
    x_cal_s = scaler.transform(x_cal)
    x_tst_s = scaler.transform(x_tst)

    x_cal_lag = _assemble_lagged_batch(x_cal_s, lag_cal, np.arange(len(x_cal_s)))
    x_tst_lag = _assemble_lagged_batch(x_tst_s, lag_tst, np.arange(len(x_tst_s)))

    # 4. Treino + Zero-Shot + Head Personalization
    norm_suffix = ", norm=ps_uda" if per_subject_norm else ""
    if model_key == "ridge_temporal":
        model_name = f"Ridge-Temporal(lags={lags}, ema={output_ema_alpha}{norm_suffix})"
        w_zs, b_zs = _fit_ridge_temporal_chunked(x_train, lag_train, y_train, alpha=ridge_alpha)
        del x_train, lag_train, y_train
        gc.collect()

        y_zs = (x_tst_lag @ w_zs + b_zs).astype(np.float32)
        w_p, b_p = _fit_ridge_temporal_chunked(x_cal_s, lag_cal, y_cal, alpha=ridge_alpha)
        y_pers = (x_tst_lag @ w_p + b_p).astype(np.float32)

    elif model_key == "biomlp_temporal":
        cfg = BioMlpConfig(
            n_temporal_blocks=1 + len(lags),
            branch_units=branch_units,
            fusion_units=fusion_units,
            epochs=epochs,
            batch_size=batch_size,
            ridge_alpha=ridge_alpha,
        )
        plugin = BioMLPRegressor(cfg)
        model_name = (
            f"BioMLP-Temporal(b{branch_units}-f{fusion_units}, lags={lags}, ema={output_ema_alpha}{norm_suffix})"
        )
        plugin.model.compile(optimizer=optimizers.Adam(cfg.learning_rate), loss="mse")

        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(len(x_train))
        n_val = max(1, int(len(x_train) * cfg.validation_split))
        val_seq = _TemporalBioMlpSequence(x_train, lag_train, y_train, perm[:n_val], 1024, False, cfg.seed)
        tr_seq = _TemporalBioMlpSequence(x_train, lag_train, y_train, perm[n_val:], batch_size, True, cfg.seed)
        plugin.model.fit(
            tr_seq,
            validation_data=val_seq,
            epochs=epochs,
            callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=cfg.early_stopping_patience, restore_best_weights=True)],
            verbose=0,
        )
        del x_train, lag_train, y_train
        gc.collect()

        y_zs = plugin.predict(x_tst_lag)
        plugin.adapt_head(x_cal_lag, y_cal)
        y_pers = plugin.predict(x_tst_lag)
    else:
        raise ValueError(f"Modelo temporal desconhecido: {model_key}")

    if output_ema_alpha < 1.0:
        y_zs = apply_causal_ema(y_zs, t_tst, r_tst, f_tst, alpha=output_ema_alpha)
        y_pers = apply_causal_ema(y_pers, t_tst, r_tst, f_tst, alpha=output_ema_alpha)

    return FoldEvaluationResult(
        fold_index=partition.fold_index,
        target_subject=partition.target_subject,
        model_name=model_name,
        zero_shot=compute_regression_metrics(y_tst, y_zs),
        personalized=compute_regression_metrics(y_tst, y_pers),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Runner LOSO Temporal Causal (Etapa 4)")
    p.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "cache_hw_causal")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    p.add_argument("--models", nargs="+", default=["ridge_temporal", "biomlp_temporal"], choices=["ridge_temporal", "biomlp_temporal"])
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--lags", type=int, nargs="+", default=[5, 10])
    p.add_argument("--output-ema", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--branch-units", type=int, default=24)
    p.add_argument("--fusion-units", type=int, default=64)
    p.add_argument("--ridge-alpha", type=float, default=10.0)
    p.add_argument("--per-subject-norm", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--single-fold-subject", type=str, default=None, help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = NpzSubjectCacheRepository(args.cache_dir)
    subjects = args.subjects if args.subjects is not None else repo.list_cached_subjects()
    lags = tuple(args.lags)

    if args.single_fold_subject is not None:
        model_key = args.models[0]
        target = args.single_fold_subject
        idx = subjects.index(target)
        part = FoldPartition(idx, target, tuple(s for s in subjects if s != target))
        fold_res = _run_temporal_fold(
            repo, part, model_key, lags, args.output_ema,
            args.epochs, args.batch_size, args.branch_units, args.fusion_units, args.ridge_alpha,
            per_subject_norm=args.per_subject_norm,
        )
        ckpt = args.out_dir / "folds" / f"{model_key}_{target}.json"
        save_fold_checkpoint(ckpt, fold_res)
        print(
            f"[Fold {idx + 1:02d}/{len(subjects):02d} | {target}] "
            f"ZS R²={fold_res.zero_shot.mean_r2:+.3f} (RMSE={fold_res.zero_shot.mean_rmse_deg:.2f}°) -> "
            f"Pers R²={fold_res.personalized.mean_r2:+.3f} (RMSE={fold_res.personalized.mean_rmse_deg:.2f}°)"
        )
        return

    print(f"Executando LOSO Temporal (lags={lags}, out_ema={args.output_ema}) em {len(subjects)} sujeitos")
    script_path = str(Path(__file__).resolve())
    summaries: list[LosoSummaryResult] = []

    for model_key in args.models:
        t0 = time.perf_counter()
        print(f"\n{'=' * 70}\nModelo: {model_key}\n{'=' * 70}")
        fold_results: list[FoldEvaluationResult] = []
        for idx, target in enumerate(subjects):
            ckpt = args.out_dir / "folds" / f"{model_key}_{target}.json"
            if ckpt.exists() and not args.overwrite:
                fold_res = load_fold_checkpoint(ckpt)
                print(
                    f"[Fold {idx + 1:02d}/{len(subjects):02d} | {target}] (cache) "
                    f"ZS R²={fold_res.zero_shot.mean_r2:+.3f} (RMSE={fold_res.zero_shot.mean_rmse_deg:.2f}°) -> "
                    f"Pers R²={fold_res.personalized.mean_r2:+.3f} (RMSE={fold_res.personalized.mean_rmse_deg:.2f}°)"
                )
            else:
                cmd = [
                    sys.executable, script_path,
                    "--cache-dir", str(args.cache_dir),
                    "--out-dir", str(args.out_dir),
                    "--models", model_key,
                    "--subjects", *subjects,
                    "--lags", *(str(x) for x in lags),
                    "--output-ema", str(args.output_ema),
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--branch-units", str(args.branch_units),
                    "--fusion-units", str(args.fusion_units),
                    "--ridge-alpha", str(args.ridge_alpha),
                    *(["--per-subject-norm"] if args.per_subject_norm else []),
                    "--single-fold-subject", target,
                ]
                subprocess.run(cmd, check=True)
                fold_res = load_fold_checkpoint(ckpt)
            fold_results.append(fold_res)

        summary = LosoSummaryResult(model_name=fold_results[0].model_name, folds=tuple(fold_results))
        print("\n" + summary.format_summary())
        summaries.append(summary)
        print(f"Tempo total ({model_key}): {time.perf_counter() - t0:.1f}s")

    export_results(summaries, args.out_dir)


if __name__ == "__main__":
    main()
