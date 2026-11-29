"""Evaluation and calibration helpers.

The leaderboard metric is Lin's concordance correlation coefficient (CCC). It
penalises differences in location and scale as well as in correlation, so most
stages end with an affine calibration onto a reference mean and standard deviation.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import r2_score


def ccc(prediction: np.ndarray, actual: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    prediction = np.asarray(prediction, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if prediction.size < 2 or actual.size < 2:
        return float("nan")
    mean_p = float(prediction.mean())
    mean_a = float(actual.mean())
    var_p = float(prediction.var())
    var_a = float(actual.var())
    cov = float(np.mean((prediction - mean_p) * (actual - mean_a)))
    denominator = var_p + var_a + (mean_p - mean_a) ** 2
    if denominator <= 1e-12:
        return 0.0
    return 2.0 * cov / denominator


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def regression_metrics(prediction: np.ndarray, actual: np.ndarray) -> dict[str, float | None]:
    prediction = np.asarray(prediction, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    error = prediction - actual
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(r2_score(actual, prediction)) if len(actual) >= 2 else None,
        "ccc": ccc(prediction, actual),
    }


def fit_affine_calibration(prediction: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Slope and intercept mapping ``prediction``'s mean/std onto ``actual``'s.

    For a fixed correlation, this mapping is the one that maximises CCC.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    pred_std = float(prediction.std())
    if pred_std <= 1e-12:
        return 1.0, float(actual.mean() - prediction.mean())
    slope = float(actual.std()) / pred_std
    intercept = float(actual.mean() - slope * prediction.mean())
    return slope, intercept


def apply_affine(prediction: np.ndarray, slope: float, intercept: float, clip: bool = True) -> np.ndarray:
    calibrated = np.asarray(prediction, dtype=np.float64) * slope + intercept
    if clip:
        calibrated = np.clip(calibrated, 0.0, 1.0)
    return calibrated


def calibrate_to_reference(
    prediction: np.ndarray, reference_mean: float, reference_std: float, clip: bool = True
) -> np.ndarray:
    """Standardise ``prediction``, then give it the reference mean and std (clipped to [0, 1])."""
    prediction = np.asarray(prediction, dtype=np.float64)
    pred_std = float(prediction.std())
    if pred_std <= 1e-12:
        calibrated = np.full_like(prediction, reference_mean)
    else:
        calibrated = (prediction - prediction.mean()) / pred_std * reference_std + reference_mean
    if clip:
        calibrated = np.clip(calibrated, 0.0, 1.0)
    return calibrated


def standardise(values: np.ndarray) -> np.ndarray:
    """Column-wise z-scores of a 2-D array (or of a 1-D array)."""
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean(axis=0)) / values.std(axis=0)
