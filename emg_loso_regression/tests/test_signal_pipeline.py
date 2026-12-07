"""Testes unitários do subsistema DSP Pipes & Filters (`domain/signal/`)."""
from __future__ import annotations

import unittest

import numpy as np

from emg_loso.domain.signal.features import compute_mav, compute_rms, compute_wl
from emg_loso.domain.signal.filtering import apply_highpass_filter, design_highpass_sos
from emg_loso.domain.signal.temporal import (
    apply_causal_ema,
    build_causal_ema_and_velocity,
    build_causal_lag_features,
    find_recording_segments,
)
from emg_loso.domain.signal.topography import (
    flat_to_topographic_grid,
    topographic_grid_to_flat,
)


class TestSignalPipeline(unittest.TestCase):
    def test_highpass_removes_dc_offset_causal(self) -> None:
        sos = design_highpass_sos(cutoff_hz=20.0, fs_hz=2052.52, order=4)
        self.assertEqual(sos.shape, (2, 6))
        dc_signal = np.full((5000, 4), 100.0, dtype=np.float32)
        filtered = apply_highpass_filter(
            dc_signal, cutoff_hz=20.0, order=4, fs_hz=2052.52, zero_phase=False
        )
        # Após transitório inicial, componente DC deve convergir para ~0
        self.assertLess(float(np.max(np.abs(filtered[-1000:]))), 1e-2)

    def test_time_domain_features_exact_values(self) -> None:
        # 1 janela, 4 amostras, 2 canais
        win = np.array([[[1.0, -2.0], [1.0, 2.0], [1.0, -2.0], [1.0, 2.0]]], dtype=np.float32)
        np.testing.assert_allclose(compute_rms(win), [[1.0, 2.0]], atol=1e-6)
        np.testing.assert_allclose(compute_mav(win), [[1.0, 2.0]], atol=1e-6)
        # WL normalizado: canal 0 tem diff=0; canal 1 tem 3 saltos de amplitude 4 -> média = 4.0
        np.testing.assert_allclose(compute_wl(win, normalize=True), [[0.0, 4.0]], atol=1e-6)

    def test_topography_exact_bijection(self) -> None:
        rng = np.random.default_rng(7)
        x_flat = rng.standard_normal((12, 384)).astype(np.float32)
        grid = flat_to_topographic_grid(x_flat)
        self.assertEqual(grid.shape, (12, 8, 8, 6))
        recovered = topographic_grid_to_flat(grid)
        np.testing.assert_array_equal(x_flat, recovered)

    def test_temporal_filters_never_leak_across_recordings(self) -> None:
        # Gravação 1 (indices 0..9): valor constante 100.0
        # Gravação 2 (indices 10..19): valor constante 1.0
        x = np.vstack([
            np.full((10, 4), 100.0, dtype=np.float32),
            np.full((10, 4), 1.0, dtype=np.float32),
        ])
        tasks = np.array([1] * 10 + [2] * 10, dtype=np.int8)
        reps = np.zeros(20, dtype=np.int8)
        freqs = np.full(20, 50, dtype=np.int8)

        segs = find_recording_segments(tasks, reps, freqs)
        self.assertEqual(segs, [(0, 10), (10, 20)])

        # 1. Lags causais: primeiros frames da gravação 2 NÃO podem conter 100.0
        lagged = build_causal_lag_features(x, tasks, reps, freqs, lags=(2, 5))
        self.assertEqual(lagged.shape, (20, 12))
        np.testing.assert_allclose(lagged[10:20], 1.0, atol=1e-6)

        # 2. EMA causal: gravação 2 constante 1.0 deve permanecer 1.0 desde o frame 10
        ema = apply_causal_ema(x, tasks, reps, freqs, alpha=0.25)
        np.testing.assert_allclose(ema[10:20], 1.0, atol=1e-6)

        # 3. EMA + Velocidade: velocidade no início da gravação 2 deve ser 0.0 (nunca -99.0!)
        ema_vel = build_causal_ema_and_velocity(x, tasks, reps, freqs, ema_alpha=0.25, vel_lag=3)
        np.testing.assert_allclose(ema_vel[10:20, :4], 1.0, atol=1e-6)
        np.testing.assert_allclose(ema_vel[10:20, 4:], 0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
