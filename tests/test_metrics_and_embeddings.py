"""Metrics, calibration and the Procrustes alignment."""

import unittest

import numpy as np

from hickathon_team37.models.embeddings import orthogonal_procrustes, unit_normalize
from hickathon_team37.metrics import (
    apply_affine,
    ccc,
    fit_affine_calibration,
    regression_metrics,
)


class MetricsTests(unittest.TestCase):
    def test_ccc_is_one_for_perfect_agreement(self) -> None:
        values = np.array([0.1, 0.2, 0.35, 0.5, 0.8])
        self.assertAlmostEqual(ccc(values, values), 1.0, places=10)

    def test_optimal_affine_calibration_reaches_pearson(self) -> None:
        rng = np.random.default_rng(0)
        prediction = rng.normal(0.5, 0.05, size=500)
        actual = 0.5 + 0.6 * (prediction - 0.5) + rng.normal(0, 0.02, size=500)
        slope, intercept = fit_affine_calibration(prediction, actual)
        calibrated = apply_affine(prediction, slope, intercept, clip=False)
        pearson = float(np.corrcoef(prediction, actual)[0, 1])
        self.assertAlmostEqual(ccc(calibrated, actual), pearson, places=8)

    def test_regression_metrics_contains_ccc(self) -> None:
        metrics = regression_metrics(np.array([0.2, 0.4]), np.array([0.3, 0.5]))
        self.assertIn("ccc", metrics)
        self.assertIn("rmse", metrics)


class ProcrustesTests(unittest.TestCase):
    def test_recovers_orthogonal_rotation(self) -> None:
        rng = np.random.default_rng(1)
        source = unit_normalize(rng.normal(size=(200, 8)))
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        target = unit_normalize(source @ q)
        rotation = orthogonal_procrustes(source, target)
        residual = np.linalg.norm(unit_normalize(source @ rotation) - target)
        self.assertLess(residual / np.sqrt(len(source)), 1e-8)


if __name__ == "__main__":
    unittest.main()
