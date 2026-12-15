"""
domain/quantization.py
----------------------
Especificação e simulação bit-accurate de aritmética em ponto fixo (`ap_fixed<W, I>`)
em NumPy puro, sem dependência de frameworks de Deep Learning.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FixedPointSpec:
    """Especificação de ponto fixo estilo Xilinx/AMD `ap_fixed<W, I>`."""

    total_bits: int = 16
    int_bits: int = 6
    round_to_nearest: bool = True

    def __post_init__(self) -> None:
        if self.total_bits <= 1 or self.int_bits < 1 or self.int_bits >= self.total_bits:
            raise ValueError(
                f"Spec ap_fixed<{self.total_bits}, {self.int_bits}> inválida."
            )

    @property
    def frac_bits(self) -> int:
        """Número de bits fracionários (`W - I`)."""
        return self.total_bits - self.int_bits

    @property
    def step(self) -> float:
        """Resolução de quantização (`2^-(W-I)`)."""
        return float(2.0 ** (-self.frac_bits))

    @property
    def min_val(self) -> float:
        """Menor valor representável em complemento de dois."""
        return float(-(2.0 ** (self.int_bits - 1)))

    @property
    def max_val(self) -> float:
        """Maior valor representável em complemento de dois."""
        return float((2.0 ** (self.int_bits - 1)) - self.step)


@dataclass(frozen=True, slots=True)
class QuantizationReport:
    """Relatório de faixa dinâmica e saturação para um conjunto de tensores."""

    spec: FixedPointSpec
    max_abs_observed: float
    n_saturated_weights: int
    total_weights: int


def quantize_ap_fixed(x: np.ndarray, spec: FixedPointSpec) -> np.ndarray:
    """Simula quantização `ap_fixed<W, I, AP_RND/AP_TRN, AP_SAT>` em float32."""
    step = spec.step
    scaled = x.astype(np.float64) / step
    q_int = np.round(scaled) if spec.round_to_nearest else np.floor(scaled)
    q_val = q_int * step
    return np.clip(q_val, spec.min_val, spec.max_val).astype(np.float32)


def quantize_half_away(x: np.ndarray, spec: FixedPointSpec) -> np.ndarray:
    """Quantização half-away-from-zero idêntica a `std::round` / `AP_RND_INF` em C++ HLS."""
    step = spec.step
    u = x.astype(np.float64) / step
    q_int = np.sign(u) * np.floor(np.abs(u) + 0.5)
    return np.clip(q_int * step, spec.min_val, spec.max_val)
