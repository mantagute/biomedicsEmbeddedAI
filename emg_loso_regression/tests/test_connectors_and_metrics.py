"""Testes unitários das métricas Multi-DoF, conectores e quantização `ap_fixed`."""
from __future__ import annotations

import unittest

import numpy as np

from emg_loso.connectors.biomlp_connector import split_edc_fds_features
from emg_loso.connectors.hls_export_connector import FixedPointSpec, quantize_ap_fixed
from emg_loso.connectors.ridge_connector import RidgeRegressor
from emg_loso.controllers.metrics import compute_regression_metrics


class TestConnectorsAndMetrics(unittest.TestCase):
    def test_metrics_perfect_and_zero_variance_guard(self) -> None:
        rng = np.random.default_rng(123)
        y_true = rng.uniform(0.0, 90.0, size=(200, 5)).astype(np.float32)
        m = compute_regression_metrics(y_true, y_true.copy())
        self.assertAlmostEqual(m.mean_rmse_deg, 0.0, places=5)
        self.assertAlmostEqual(m.mean_r2, 1.0, places=5)
        self.assertAlmostEqual(m.mean_pearson_r, 1.0, places=5)

        # Dedo 0 constante (variância nula) não deve lançar ZeroDivisionError
        y_const = y_true.copy()
        y_const[:, 0] = 10.0
        m_const = compute_regression_metrics(y_const, y_const + 1.0)
        self.assertTrue(np.isnan(m_const.per_finger[0].r2))
        self.assertTrue(np.isfinite(m_const.mean_r2))

    def test_split_edc_fds_exact_channels_single_and_temporal(self) -> None:
        # Marca cada canal com seu índice 0..383
        row = np.arange(384, dtype=np.float32)[None, :]
        x_edc, x_fds = split_edc_fds_features(row)
        self.assertEqual(x_edc.shape, (1, 192))
        self.assertEqual(x_fds.shape, (1, 192))
        # RMS_EDC = 0..63, MAV_EDC = 128..191, WL_EDC = 256..319
        np.testing.assert_array_equal(x_edc[0, :64], np.arange(0, 64))
        np.testing.assert_array_equal(x_edc[0, 64:128], np.arange(128, 192))
        np.testing.assert_array_equal(x_fds[0, :64], np.arange(64, 128))
        np.testing.assert_array_equal(x_fds[0, 128:192], np.arange(320, 384))

        # 3 blocos temporais (1152 -> 576 EDC + 576 FDS)
        row3 = np.concatenate([row, row + 1000.0, row + 2000.0], axis=1)
        edc3, fds3 = split_edc_fds_features(row3)
        self.assertEqual(edc3.shape, (1, 576))
        self.assertEqual(fds3.shape, (1, 576))
        np.testing.assert_array_equal(edc3[0, 192:256], np.arange(0, 64) + 1000.0)

    def test_split_edc_fds_mld_bfm_96_single_and_temporal(self) -> None:
        row = np.arange(96, dtype=np.float32)[None, :]
        x_edc, x_fds = split_edc_fds_features(row, n_features_per_muscle=48)

        self.assertEqual(x_edc.shape, (1, 48))
        self.assertEqual(x_fds.shape, (1, 48))
        # EDC = Sigma[0:16], Phi[32:48], Omega[64:80]
        np.testing.assert_array_equal(x_edc[0, 0:16], np.arange(0, 16))
        np.testing.assert_array_equal(x_edc[0, 16:32], np.arange(32, 48))
        np.testing.assert_array_equal(x_edc[0, 32:48], np.arange(64, 80))
        # FDS = Sigma[16:32], Phi[48:64], Omega[80:96]
        np.testing.assert_array_equal(x_fds[0, 0:16], np.arange(16, 32))
        np.testing.assert_array_equal(x_fds[0, 16:32], np.arange(48, 64))
        np.testing.assert_array_equal(x_fds[0, 32:48], np.arange(80, 96))

        # 3 blocos temporais (96 * 3 = 288 -> 144 EDC + 144 FDS)
        row3 = np.concatenate([row, row + 1000.0, row + 2000.0], axis=1)
        edc3, fds3 = split_edc_fds_features(row3, n_features_per_muscle=48)
        self.assertEqual(edc3.shape, (1, 144))
        self.assertEqual(fds3.shape, (1, 144))
        np.testing.assert_array_equal(edc3[0, 48:64], np.arange(0, 16) + 1000.0)

    def test_ridge_regressor_chunked_recovers_linear_truth(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((500, 16)).astype(np.float32)
        w_true = rng.standard_normal((16, 5)).astype(np.float32)
        b_true = np.array([1.0, -2.0, 3.0, 0.5, -1.5], dtype=np.float32)
        y = x @ w_true + b_true

        reg = RidgeRegressor(alpha=1e-4, chunk_size=128)
        reg.fit_backbone(x, y)
        y_pred = reg.predict(x)
        np.testing.assert_allclose(y_pred, y, atol=1e-3)

    def test_quantize_ap_fixed_saturation_behavior(self) -> None:
        angles = np.array([-10.0, 20.0, 95.5, 120.25], dtype=np.float32)
        spec_16_6 = FixedPointSpec(total_bits=16, int_bits=6)
        spec_16_8 = FixedPointSpec(total_bits=16, int_bits=8)

        q6 = quantize_ap_fixed(angles, spec_16_6)
        q8 = quantize_ap_fixed(angles, spec_16_8)

        # Em <16, 6>, ângulos > 32° saturam em max_val (~31.999)
        self.assertAlmostEqual(float(q6[2]), spec_16_6.max_val, places=4)
        # Em <16, 8>, ângulos até 127.99° são representados exatamente
        np.testing.assert_allclose(q8, angles, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
