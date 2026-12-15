"""
controllers/hls_export_controller.py
------------------------------------
Orquestração da geração de vetores golden bit-accurate para Vitis HLS.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from emg_loso.config import TEST_REPS
from emg_loso.controllers.loso_controller import FeatureStandardizer
from emg_loso.domain.entities import SubjectDataset
from emg_loso.domain.quantization import FixedPointSpec, quantize_ap_fixed, quantize_half_away
from emg_loso.domain.signal.temporal import find_recording_segments


def standardize_like_hls(
    x_raw_seq: np.ndarray,
    scaler: FeatureStandardizer,
    raw_spec: FixedPointSpec,
    w_spec: FixedPointSpec,
) -> np.ndarray:
    """Reproduz bit-a-bit a padronização `hls_acc_t` + `std::round` executada no kernel C++ HLS."""
    assert scaler.mean_ is not None and scaler.scale_ is not None
    acc_spec = FixedPointSpec(32, 16)
    x_q = quantize_half_away(x_raw_seq, raw_spec)
    mean_q = quantize_half_away(scaler.mean_, raw_spec)
    inv_q = quantize_half_away((1.0 / scaler.scale_).astype(np.float32), w_spec)
    diff = quantize_half_away(x_q - mean_q, acc_spec)
    prod = quantize_half_away(diff * inv_q, acc_spec)
    return quantize_half_away(prod, w_spec).astype(np.float32)


def step_by_step_golden(
    x_norm_seq: np.ndarray,
    lags: tuple[int, ...],
    forward_fn: Callable[..., np.ndarray],
    folded_layers,
    w_spec: FixedPointSpec,
) -> np.ndarray:
    """Executa inferência causal frame a frame + OutEMA (>> 2) bit-accurate."""
    n_steps = len(x_norm_seq)
    y_out = np.zeros((n_steps, 5), dtype=np.float32)
    ema = np.zeros(5, dtype=np.float32)

    for t in range(n_steps):
        parts = [x_norm_seq[t]]
        for d in lags:
            parts.append(x_norm_seq[max(0, t - d)])
        x_lag = np.concatenate(parts, axis=0)[None, :]
        y_raw = forward_fn(x_lag, folded_layers, spec=w_spec)[0]
        if t == 0:
            ema = y_raw
        else:
            delta = quantize_ap_fixed(y_raw - ema, w_spec)
            step_ema = quantize_ap_fixed(delta * np.float32(0.25), w_spec)
            ema = quantize_ap_fixed(ema + step_ema, w_spec)
        y_out[t] = ema
    return y_out


def find_clean_test_segment(ds: SubjectDataset, n_steps: int) -> np.ndarray:
    """Retorna `x_raw_seq` `(n_steps, F)` limpo no início de uma gravação de `rep2`."""
    for start, end in find_recording_segments(ds.task_ids, ds.rep_ids, ds.freq_codes):
        if int(ds.rep_ids[start]) in TEST_REPS and (end - start) >= n_steps:
            seg = ds.x_flat[start : start + n_steps]
            if np.isfinite(seg).all():
                return seg.copy()
    raise RuntimeError(f"Nenhum segmento limpo de {n_steps} passos encontrado em {ds.subject}.")
