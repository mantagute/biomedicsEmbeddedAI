"""
domain/signal/mld_bfm.py
------------------------
Estágio 3 alternativo do Pipeline DSP (Linha B — Features Biomédicas Espaciais):
Extração de Descritores Lineares Multicanal via Block Field Method (MLD-BFM)
escrita Hand-Made em NumPy puro.

Atribuição Científica:
Esta implementação é diretamente inspirada e fundamentada na abordagem proposta por:
- Molinari, R. G., & Elias, L. A. (2026). "Do Spatial Descriptors Improve
  Multi-DoF Finger Movement Decoding from HD sEMG?" (arXiv:2512.13870), que
  aplica o Block Field Method (BFM) com blocos espaciais 2x2 não-sobrepostos
  sobre matrizes HD-sEMG 8x8 (EDC e FDS) em janelas de 0,15 s.
- Wackermann, J. (1999). "Towards a quantitative characterisation of functional
  states of the brain: from the non-linear methodology to the global linear
  description." International Journal of Psychophysiology, 34(1), 65-80
  (formulação matemática original dos descritores Sigma, Phi e Omega).

Layout de saída (96 features para blocos 2x2 não-sobrepostos em duas grades 8x8):
    [Sigma_EDC(16) | Sigma_FDS(16) | Phi_EDC(16) | Phi_FDS(16) | Omega_EDC(16) | Omega_FDS(16)]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from emg_loso.config import (
    EMG_SAMPLE_RATE_HZ,
    GRID_COLS,
    GRID_ROWS,
    N_EMG_CHANNELS,
    N_GRIDS,
)
from emg_loso.domain.enums import FeatureSet
from emg_loso.domain.exceptions import ContractViolationError, InvalidSignalShapeError

MLD_DESCRIPTOR_NAMES: Final[tuple[str, ...]] = ("sigma", "phi", "omega")
N_MLD_DESCRIPTORS: Final[int] = len(MLD_DESCRIPTOR_NAMES)  # 3
DEFAULT_BLOCK_SIZE: Final[int] = 2
DEFAULT_EPS: Final[float] = 1e-12

def partition_into_spatial_blocks(
    windows: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> np.ndarray:
    """Particiona `(N, W, 128)` em blocos espaciais `b x b` não-sobrepostos `(N, B, W, b*b)`.

    Para `block_size=2` sobre duas grades `8x8` (EDC e FDS):
    - `B = 2 * (8 // 2) * (8 // 2) = 32` blocos (`0..15` EDC, `16..31` FDS);
    - cada bloco contém `K = 4` eletrodos fisicamente adjacentes ao longo de `W` amostras.
    """
    if windows.ndim != 3 or windows.shape[2] != N_EMG_CHANNELS:
        raise InvalidSignalShapeError(
            f"Esperado tensor 3D (N, W, {N_EMG_CHANNELS}), recebido {windows.shape}."
        )
    if windows.shape[1] < 2:
        raise InvalidSignalShapeError(
            f"A janela temporal precisa de W >= 2 amostras para calcular Phi; recebido W={windows.shape[1]}."
        )
    if block_size <= 0 or (GRID_ROWS % block_size) != 0 or (GRID_COLS % block_size) != 0:
        raise ContractViolationError(
            f"block_size={block_size} deve dividir exatamente a grade {GRID_ROWS}x{GRID_COLS}."
        )

    n_windows, n_samples, _ = windows.shape
    n_block_rows = GRID_ROWS // block_size
    n_block_cols = GRID_COLS // block_size
    n_blocks_total = N_GRIDS * n_block_rows * n_block_cols
    k_channels = block_size * block_size

    # (N, W, 2, 4, 2, 4, 2) -> (N, 2, 4, 4, W, 2, 2) -> (N, 32, W, 4)
    grid = windows.reshape(
        n_windows,
        n_samples,
        N_GRIDS,
        n_block_rows,
        block_size,
        n_block_cols,
        block_size,
    )
    blocks = grid.transpose(0, 2, 3, 5, 1, 4, 6).reshape(
        n_windows, n_blocks_total, n_samples, k_channels
    )
    return blocks

def compute_sigma(blocks: np.ndarray) -> np.ndarray:
    """Effective Field Strength (Sigma): raiz da energia média espaço-temporal do bloco."""
    blocks_f64 = np.asarray(blocks, dtype=np.float64)
    centered = blocks_f64 - np.mean(blocks_f64, axis=2, keepdims=True)
    mean_energy = np.mean(np.square(centered), axis=(2, 3))
    return np.sqrt(np.maximum(mean_energy, 0.0)).astype(np.float32)

def compute_phi(
    blocks: np.ndarray,
    fs_hz: float = EMG_SAMPLE_RATE_HZ,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Field-Strength Variation Rate (Phi, em Hz): mobilidade de Hjorth multicanal."""
    blocks_f64 = np.asarray(blocks, dtype=np.float64)
    centered = blocks_f64 - np.mean(blocks_f64, axis=2, keepdims=True)
    diffs = np.diff(centered, axis=2)

    diff_power = np.mean(np.square(diffs), axis=(2, 3))
    field_power = np.mean(np.square(centered), axis=(2, 3))

    ratio = np.where(field_power > eps, diff_power / np.maximum(field_power, eps), 0.0)
    phi = (fs_hz / (2.0 * np.pi)) * np.sqrt(np.maximum(ratio, 0.0))
    return phi.astype(np.float32)

def compute_omega(blocks: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Spatial Complexity (Omega in [1, K]): perplexidade espectral da covariância KxK."""
    blocks_f64 = np.asarray(blocks, dtype=np.float64)
    centered = blocks_f64 - np.mean(blocks_f64, axis=2, keepdims=True)
    n_samples = centered.shape[2]

    # Covariância espacial vetorizada: (N, B, K, K) via einsum
    cov = np.einsum("nbti,nbtj->nbij", centered, centered) / float(n_samples)

    # eigvalsh garante autovalores reais ordenados para matrizes simétricas
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    total_var = np.sum(eigvals, axis=-1, keepdims=True)

    safe_total = np.where(total_var > eps, total_var, 1.0)
    probs = np.where(total_var > eps, eigvals / safe_total, 0.0)

    # Limite exato 0 * ln(0) = 0; se bloco silencioso, entropy = 0 -> Omega = 1.0
    log_probs = np.where(probs > 0.0, np.log(np.where(probs > 0.0, probs, 1.0)), 0.0)
    entropy = -np.sum(probs * log_probs, axis=-1)
    omega = np.exp(entropy)
    return omega.astype(np.float32)

def extract_mld_bfm_features(
    windows: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    fs_hz: float = EMG_SAMPLE_RATE_HZ,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Extrai `[Sigma | Phi | Omega]` em passe único fundido (BLAS matmul + reuso de tr(C))."""
    blocks = partition_into_spatial_blocks(windows, block_size=block_size)
    blocks_f32 = np.asarray(blocks, dtype=np.float32)
    centered = blocks_f32 - np.mean(blocks_f32, axis=2, keepdims=True)
    n_samples = centered.shape[2]
    k_channels = centered.shape[3]

    # 1) Covariância espacial (N, B, K, K) via BLAS matmul (fp32) -> promove só KxK para fp64
    cov_f64 = (
        np.matmul(centered.swapaxes(-1, -2), centered).astype(np.float64)
        / float(n_samples)
    )

    # 2) Identidade algébrica: tr(C) / K == energia média do campo == Sigma^2
    field_power = np.trace(cov_f64, axis1=-2, axis2=-1) / float(k_channels)
    sigma = np.sqrt(np.maximum(field_power, 0.0)).astype(np.float32)

    # 3) Phi reutiliza `field_power` sem re-elevar `centered` ao quadrado
    diffs = np.diff(centered, axis=2)
    diff_power = np.mean(np.square(diffs), axis=(2, 3), dtype=np.float64)
    ratio = np.where(field_power > eps, diff_power / np.maximum(field_power, eps), 0.0)
    phi = ((fs_hz / (2.0 * np.pi)) * np.sqrt(np.maximum(ratio, 0.0))).astype(np.float32)

    # 4) Omega via eigvalsh no tensor minúsculo (N, B, 4, 4) em fp64
    eigvals = np.maximum(np.linalg.eigvalsh(cov_f64), 0.0)
    total_var = np.sum(eigvals, axis=-1, keepdims=True)
    safe_total = np.where(total_var > eps, total_var, 1.0)
    probs = np.where(total_var > eps, eigvals / safe_total, 0.0)
    log_probs = np.where(probs > 0.0, np.log(np.where(probs > 0.0, probs, 1.0)), 0.0)
    omega = np.exp(-np.sum(probs * log_probs, axis=-1)).astype(np.float32)

    return np.concatenate([sigma, phi, omega], axis=1).astype(np.float32, copy=False)

@dataclass(frozen=True, slots=True)
class MldBfmFeatureExtractor:
    """Implementação MLD-BFM (Molinari & Elias, 2026) de `FeatureExtractorPort`."""

    block_size: int = DEFAULT_BLOCK_SIZE
    fs_hz: float = EMG_SAMPLE_RATE_HZ
    eps: float = DEFAULT_EPS

    def __post_init__(self) -> None:
        if self.block_size != DEFAULT_BLOCK_SIZE:
            raise ContractViolationError(
                f"FeatureSet.MLD_BFM_96 exige block_size={DEFAULT_BLOCK_SIZE}; "
                f"recebido {self.block_size}."
            )
        if self.fs_hz <= 0.0:
            raise ContractViolationError(f"fs_hz deve ser > 0; recebido {self.fs_hz}.")

    @property
    def feature_set(self) -> FeatureSet:
        """Retorna `FeatureSet.MLD_BFM_96`."""
        return FeatureSet.MLD_BFM_96

    def extract(self, windows: np.ndarray) -> np.ndarray:
        """Extrai matriz `(N, 96)` de descritores `[Sigma | Phi | Omega]`."""
        return extract_mld_bfm_features(
            windows,
            block_size=self.block_size,
            fs_hz=self.fs_hz,
            eps=self.eps,
        )