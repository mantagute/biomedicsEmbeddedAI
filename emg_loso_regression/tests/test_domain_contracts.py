"""Testes unitários dos contratos de domínio e barreiras anti-leakage (RFC-0001)."""
from __future__ import annotations

import unittest

import numpy as np

from emg_loso.domain.entities import FoldPartition, SubjectDataset
from emg_loso.domain.exceptions import DataLeakageViolationError, InvalidSignalShapeError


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


if __name__ == "__main__":
    unittest.main()
