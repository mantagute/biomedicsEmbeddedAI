"""Testes unitários dos contratos de domínio e barreiras anti-leakage (RFC-0001)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from emg_loso.controllers.loso_controller import FoldEvaluationResult
from emg_loso.controllers.metrics import FingerMetrics, RegressionMetrics
from emg_loso.domain.entities import FoldPartition, SubjectDataset
from emg_loso.domain.enums import FeatureSet
from emg_loso.domain.exceptions import DataLeakageViolationError, InvalidSignalShapeError
from emg_loso.domain.ports import FeatureExtractorPort
from emg_loso.domain.quantization import FixedPointSpec, quantize_ap_fixed, quantize_half_away
from emg_loso.domain.signal.features import TimeDomainFeatureExtractor
from emg_loso.repositories.results_repository import load_fold_checkpoint, save_fold_checkpoint
from emg_loso.repositories.cache_repository import NpzSubjectCacheRepository


class TestDomainContracts(unittest.TestCase):
    def test_fold_partition_blocks_subject_leakage(self) -> None:
        with self.assertRaises(DataLeakageViolationError):
            FoldPartition(
                fold_index=0,
                target_subject="Sub001",
                source_subjects=("Sub001", "Sub002"),
            )

    def test_subject_dataset_calibration_vs_test_split(self) -> None:
        x = np.arange(10 * 384, dtype=np.float32).reshape(10, 384)
        y = np.zeros((10, 5), dtype=np.float32)
        reps = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2], dtype=np.int8)
        tasks = np.ones(10, dtype=np.int8)
        freqs = np.full(10, 50, dtype=np.int8)

        ds = SubjectDataset("Sub001", x, y, reps, tasks, freqs)
        x_cal, y_cal = ds.get_calibration_split()
        x_tst, y_tst = ds.get_test_split()

        self.assertEqual(x_cal.shape, (6, 384))
        self.assertEqual(y_cal.shape, (6, 5))
        self.assertEqual(x_tst.shape, (4, 384))
        self.assertEqual(y_tst.shape, (4, 5))

    def test_subject_dataset_accepts_temporal_multiples_and_rejects_invalid(self) -> None:
        y = np.zeros((4, 5), dtype=np.float32)
        reps = np.array([0, 0, 2, 2], dtype=np.int8)
        tasks = np.ones(4, dtype=np.int8)
        freqs = np.full(4, 50, dtype=np.int8)

        # Múltiplo válido 384 * 3 = 1152 (ex.: lags 50ms e 100ms)
        ds = SubjectDataset("Sub001", np.zeros((4, 1152), dtype=np.float32), y, reps, tasks, freqs)
        self.assertEqual(ds.x_flat.shape, (4, 1152))

        # Dimensão inválida (não múltiplo de 384)
        with self.assertRaises(InvalidSignalShapeError):
            SubjectDataset("Sub001", np.zeros((4, 100), dtype=np.float32), y, reps, tasks, freqs)

    def test_feature_set_contracts_and_td_extractor(self) -> None:
        self.assertEqual(FeatureSet.TD_CLASSIC_384.n_features, 384)
        self.assertEqual(FeatureSet.TD_CLASSIC_384.n_features_per_muscle, 192)
        self.assertEqual(FeatureSet.MLD_BFM_96.n_features, 96)
        self.assertEqual(FeatureSet.MLD_BFM_96.n_features_per_muscle, 48)

        y = np.zeros((4, 5), dtype=np.float32)
        reps = np.array([0, 0, 2, 2], dtype=np.int8)
        tasks = np.ones(4, dtype=np.int8)
        freqs = np.full(4, 50, dtype=np.int8)

        ds_96 = SubjectDataset(
            "Sub001",
            np.zeros((4, 96 * 4), dtype=np.float32),  # 4 lags = 384 features
            y,
            reps,
            tasks,
            freqs,
            feature_set=FeatureSet.MLD_BFM_96,
        )
        self.assertEqual(ds_96.feature_set, FeatureSet.MLD_BFM_96)
        with self.assertRaises(InvalidSignalShapeError):
            SubjectDataset(
                "Sub001",
                np.zeros((4, 100), dtype=np.float32),
                y,
                reps,
                tasks,
                freqs,
                feature_set=FeatureSet.MLD_BFM_96,
            )

        extractor: FeatureExtractorPort = TimeDomainFeatureExtractor(normalize_wl=True)
        self.assertEqual(extractor.feature_set, FeatureSet.TD_CLASSIC_384)
        windows = np.ones((2, 10, 128), dtype=np.float32)
        feats = extractor.extract(windows)
        self.assertEqual(feats.shape, (2, 384))

    def test_domain_quantization_half_away_vs_round_to_even(self) -> None:
        spec = FixedPointSpec(total_bits=4, int_bits=3)  # step = 0.5, range [-4.0, 3.5]
        vals = np.array([-0.75, -0.25, 0.25, 0.75, 10.0], dtype=np.float32)
        q_half_away = quantize_half_away(vals, spec)
        q_np_round = quantize_ap_fixed(vals, spec)

        # std::round / AP_RND_INF arredonda exatamente 0.5 para longe de zero
        np.testing.assert_allclose(q_half_away, np.array([-1.0, -0.5, 0.5, 1.0, 3.5]))
        # np.round usa round-to-even (banker's rounding)
        np.testing.assert_allclose(q_np_round, np.array([-1.0, 0.0, 0.0, 1.0, 3.5]))

    def test_results_repository_checkpoint_roundtrip(self) -> None:
        fm = FingerMetrics("thumb_z", 12.5, 9.1, 10.2, 0.75, 0.88)
        rm = RegressionMetrics((fm,), 12.5, 9.1, 10.2, 0.75, 0.88)
        fold = FoldEvaluationResult(
            fold_index=0,
            target_subject="Sub001",
            model_name="BioMLP-Temporal",
            zero_shot=rm,
            personalized=rm,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "folds" / "biomlp_Sub001.json"
            save_fold_checkpoint(ckpt_path, fold)
            loaded = load_fold_checkpoint(ckpt_path)
            self.assertEqual(loaded, fold)

    def test_cache_repository_roundtrip_preserves_mld_bfm_96(self) -> None:
        ds = SubjectDataset(
            subject="Sub001",
            x_flat=np.ones((6, 96), dtype=np.float32),
            y_angles=np.zeros((6, 5), dtype=np.float32),
            rep_ids=np.array([0, 0, 1, 1, 2, 2], dtype=np.int8),
            task_ids=np.ones(6, dtype=np.int8),
            freq_codes=np.full(6, 50, dtype=np.int8),
            feature_set=FeatureSet.MLD_BFM_96,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = NpzSubjectCacheRepository(tmpdir, feature_set=FeatureSet.MLD_BFM_96)
            repo.save_subject(ds)
            loaded = repo.load_subject("Sub001")
            self.assertEqual(loaded.feature_set, FeatureSet.MLD_BFM_96)
            self.assertEqual(loaded.x_flat.shape, (6, 96))

if __name__ == "__main__":
    unittest.main()
