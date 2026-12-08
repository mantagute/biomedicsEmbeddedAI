"""
domain/signal/temporal.py
-------------------------
Estágio opcional *Pipes & Filters* (0 I/O): Contexto Temporal Causal Biomecânico.

Motivação Fisiológica (Checkpoint 2):
- O EMG de superfície precede a cinemática articular pelo Atraso Eletromecânico
  (EMD, ~50-100 ms) e os dedos possuem inércia viscoelástica (movimento suave
  a 0.5-0.75 Hz).
- Todas as transformações aqui são estritamente causais (`y[t]` depende apenas
  de `x[<= t]`) e respeitam as fronteiras exatas entre gravações (mudança de
  `(task_id, rep_id, freq_code)`), garantindo zero vazamento temporal entre
  tarefas ou repetições e isomorfismo direto com um shift-register em BRAM.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def find_recording_segments(
    task_ids: np.ndarray,
    rep_ids: np.ndarray,
    freq_codes: np.ndarray,
) -> list[tuple[int, int]]:
    """Retorna lista de intervalos `[start, end)` contíguos pertencentes à mesma gravação."""
    n = len(task_ids)
    if n == 0:
        return []
    if not (len(rep_ids) == n and len(freq_codes) == n):
        raise ValueError("task_ids, rep_ids e freq_codes devem ter o mesmo comprimento.")

    changed = (
        (task_ids[1:] != task_ids[:-1])
        | (rep_ids[1:] != rep_ids[:-1])
        | (freq_codes[1:] != freq_codes[:-1])
    )
    boundaries = np.flatnonzero(changed) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def compute_causal_lag_indices(
    task_ids: np.ndarray,
    rep_ids: np.ndarray,
    freq_codes: np.ndarray,
    lags: Sequence[int] = (5, 10),
) -> np.ndarray:
    """Retorna matriz `int32` `(N, len(lags))` com índices causais clamped por gravação.

    Permite montar `[x(t), x(t-d1), x(t-d2)]` sob demanda por lote (zero cópia de 15+ GB).
    """
    n = len(task_ids)
    out = np.empty((n, len(lags)), dtype=np.int32)
    segments = find_recording_segments(task_ids, rep_ids, freq_codes)
    for k, lag in enumerate(lags):
        if lag <= 0:
            raise ValueError(f"Lag causal deve ser > 0; recebido {lag}.")
        for start, end in segments:
            seg_len = end - start
            out[start:end, k] = np.maximum(0, np.arange(seg_len, dtype=np.int32) - lag) + start
    return out


def build_causal_lag_features(
    x: np.ndarray,
    task_ids: np.ndarray,
    rep_ids: np.ndarray,
    freq_codes: np.ndarray,
    lags: Sequence[int] = (5, 10),
) -> np.ndarray:
    """Concatena `[x(t), x(t - d1), x(t - d2), ...]` respeitando fronteiras de gravação.

    A 100 Hz (10 ms/passo), `lags=(5, 10)` corresponde a atrasos causais de 50 ms e 100 ms.
    Nos primeiros `d` frames de cada gravação, repete o frame inicial (hold-initial).
    """
    n, feat_dim = x.shape
    out = np.empty((n, feat_dim * (1 + len(lags))), dtype=np.float32)
    out[:, :feat_dim] = x
    segments = find_recording_segments(task_ids, rep_ids, freq_codes)

    for k, lag in enumerate(lags, start=1):
        if lag <= 0:
            raise ValueError(f"Lag causal deve ser > 0; recebido {lag}.")
        col0 = k * feat_dim
        col1 = col0 + feat_dim
        for start, end in segments:
            seg_len = end - start
            idx = np.maximum(0, np.arange(seg_len) - lag) + start
            out[start:end, col0:col1] = x[idx]
    return out


def apply_causal_ema(
    signals: np.ndarray,
    task_ids: np.ndarray,
    rep_ids: np.ndarray,
    freq_codes: np.ndarray,
    alpha: float = 0.2,
) -> np.ndarray:
    """Filtro passa-baixa causal de 1ª ordem (EMA) por gravação: `y[t] = a*x[t] + (1-a)*y[t-1]`.

    Em hardware (FPGA), custa apenas 2 multiplicações e 1 registrador por canal,
    sendo ideal tanto para envelope temporal quanto para suavização cinemática da saída.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha deve estar em (0, 1]; recebido {alpha}.")
    out = np.empty_like(signals, dtype=np.float32)
    one_minus_a = np.float32(1.0 - alpha)
    a32 = np.float32(alpha)
    segments = find_recording_segments(task_ids, rep_ids, freq_codes)

    for start, end in segments:
        out[start] = signals[start]
        for t in range(start + 1, end):
            out[t] = a32 * signals[t] + one_minus_a * out[t - 1]
    return out


def build_causal_ema_and_velocity(
    x: np.ndarray,
    task_ids: np.ndarray,
    rep_ids: np.ndarray,
    freq_codes: np.ndarray,
    ema_alpha: float = 0.15,
    vel_lag: int = 5,
) -> np.ndarray:
    """Constrói representação compacta `(N, 2*F)`: `[EMA_causal(x(t)), x(t) - x(t - vel_lag)]`.

    Combina envelope suavizado (redução de variância estocástica do EMG) com
    velocidade de recrutamento muscular (distinção flexão vs. extensão / EMD).
    """
    n, feat_dim = x.shape
    ema = apply_causal_ema(x, task_ids, rep_ids, freq_codes, alpha=ema_alpha)
    vel = np.empty((n, feat_dim), dtype=np.float32)
    segments = find_recording_segments(task_ids, rep_ids, freq_codes)
    for start, end in segments:
        seg_len = end - start
        idx = np.maximum(0, np.arange(seg_len) - vel_lag) + start
        vel[start:end] = ema[start:end] - ema[idx]
    return np.concatenate((ema, vel), axis=1)
