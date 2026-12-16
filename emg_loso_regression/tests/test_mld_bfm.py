"""Testes unitários das invariantes físicas e numéricas do extrator MLD-BFM (Escopo B1)."""
from __future__ import annotations

import unittest

import numpy as np

from emg_loso.config import EMG_SAMPLE_RATE_HZ
from emg_loso.domain.enums import FeatureSet
from emg_loso.domain.exceptions import ContractViolationError, InvalidSignalShapeError
from emg_loso.domain.ports import FeatureExtractorPort
from emg_loso.domain.signal.mld_bfm import (
    MldBfmFeatureExtractor,
    compute_omega,
    compute_phi,
    compute_sigma,
    partition_into_spatial_blocks,
)


class TestMldBfmFeatures(unittest.TestCase):
    def test_spatial_block_partition_preserves_edc_fds_topology(self) -> None:
        # 1 janela, 20 amostras, 128 canais: injeta sinal só no bloco 2x2 (0,0) do EDC -> canais 0, 1, 8, 9
        windows = np.zeros((1, 20, 128), dtype=np.float32)
        t = np.arange(20, dtype=np.float32)
        wave = np.sin(2.0 * np.pi * t / 10.0)
        for ch in (0, 1, 8, 9):
            windows[0, :, ch] = wave

        blocks = partition_into_spatial_blocks(windows, block_size=2)
        self.assertEqual(blocks.shape, (1, 32, 20, 4))

        sigma = compute_sigma(blocks)
        self.assertGreater(sigma[0, 0], 0.5)
        np.testing.assert_allclose(sigma[0, 1:], 0.0, atol=1e-7)

    def test_omega_bounds_rank1_vs_orthogonal_hadamard(self) -> None:
        # 1 janela, 2 blocos: bloco 0 = rank-1 (Omega == 1), bloco 1 = 4 canais ortogonais (Omega == 4)
        n_samples = 200
        t = np.arange(n_samples, dtype=np.float64)
        s0 = np.sin(2.0 * np.pi * 1.0 * t / n_samples)
        s1 = np.sin(2.0 * np.pi * 2.0 * t / n_samples)
        s2 = np.sin(2.0 * np.pi * 3.0 * t / n_samples)
        s3 = np.sin(2.0 * np.pi * 4.0 * t / n_samples)

        blocks = np.zeros((1, 2, n_samples, 4), dtype=np.float64)
        # Bloco 0: todos os 4 eletrodos idênticos -> 1 única fonte espacial
        blocks[0, 0] = np.stack([s0, s0, s0, s0], axis=-1)
        # Bloco 1: 4 modos ortogonais de mesma energia -> 4 fontes independentes
        blocks[0, 1] = np.stack([s0, s1, s2, s3], axis=-1)

        omega = compute_omega(blocks)
        self.assertAlmostEqual(float(omega[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(omega[0, 1]), 4.0, places=4)

    def test_scale_invariance_of_omega_and_phi_linearity_of_sigma(self) -> None:
        rng = np.random.default_rng(42)
        blocks = rng.standard_normal((3, 32, 308, 4))
        scale = 5.0

        sig_1 = compute_sigma(blocks)
        sig_5 = compute_sigma(blocks * scale)
        phi_1 = compute_phi(blocks)
        phi_5 = compute_phi(blocks * scale)
        omg_1 = compute_omega(blocks)
        omg_5 = compute_omega(blocks * scale)

        np.testing.assert_allclose(sig_5, sig_1 * scale, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(phi_5, phi_1, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(omg_5, omg_1, rtol=1e-5, atol=1e-5)

    def test_phi_tracks_known_sinusoid_frequency_hz(self) -> None:
        f0 = 80.0
        n_samples = 2052  # ~1 segundo inteiro
        t = np.arange(n_samples, dtype=np.float64) / EMG_SAMPLE_RATE_HZ
        sine = np.sin(2.0 * np.pi * f0 * t)
        blocks = np.repeat(sine[None, None, :, None], 4, axis=3)

        phi = compute_phi(blocks, fs_hz=EMG_SAMPLE_RATE_HZ)
        # Em diferenças finitas, f_est = (fs/pi)*sin(pi*f0/fs) ~ 79.8 Hz
        self.assertLess(abs(float(phi[0, 0]) - f0), 0.5)

    def test_silent_block_guard_and_extractor_contract(self) -> None:
        extractor: FeatureExtractorPort = MldBfmFeatureExtractor()
        self.assertEqual(extractor.feature_set, FeatureSet.MLD_BFM_96)

        zeros = np.zeros((2, 308, 128), dtype=np.float32)
        feats = extractor.extract(zeros)
        self.assertEqual(feats.shape, (2, 96))
        self.assertEqual(feats.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(feats)))

        # Sigma=0, Phi=0, Omega=1.0
        np.testing.assert_allclose(feats[:, :64], 0.0, atol=1e-7)
        np.testing.assert_allclose(feats[:, 64:], 1.0, atol=1e-6)

        with self.assertRaises(InvalidSignalShapeError):
            extractor.extract(np.zeros((2, 308, 64), dtype=np.float32))
        with self.assertRaises(ContractViolationError):
            MldBfmFeatureExtractor(block_size=4)

    def test_fused_extractor_matches_reference_functions(self) -> None:
        rng = np.random.default_rng(7)
        windows = rng.standard_normal((4, 308, 128)).astype(np.float32)
        blocks = partition_into_spatial_blocks(windows, block_size=2)

        ref = np.concatenate(
            [compute_sigma(blocks), compute_phi(blocks), compute_omega(blocks)],
            axis=1,
        )
        fused = MldBfmFeatureExtractor().extract(windows)
        np.testing.assert_allclose(fused, ref, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()