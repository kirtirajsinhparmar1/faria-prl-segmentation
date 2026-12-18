from __future__ import annotations

import numpy as np

from .errors import PRLError


def binary_metrics(
    prediction: np.ndarray, reference: np.ndarray, voxel_volume_mm3: float
) -> dict[str, int | float | None]:
    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(reference, dtype=bool)
    if pred.shape != truth.shape:
        raise PRLError("metric masks must have identical shapes")
    if voxel_volume_mm3 <= 0 or not np.isfinite(voxel_volume_mm3):
        raise PRLError("voxel volume must be positive and finite")
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    denominator = 2 * tp + fp + fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": (2 * tp / denominator) if denominator else None,
        "prediction_volume_mm3": float(pred.sum() * voxel_volume_mm3),
        "reference_volume_mm3": float(truth.sum() * voxel_volume_mm3),
    }


def label_metrics(
    prediction: np.ndarray, reference: np.ndarray, affine_mm: np.ndarray
) -> dict[str, dict[str, int | float | None]]:
    pred, truth = np.asarray(prediction), np.asarray(reference)
    if pred.shape != truth.shape or pred.ndim != 3:
        raise PRLError("native-grid label masks must be matching 3D arrays")
    voxel_volume = float(abs(np.linalg.det(np.asarray(affine_mm)[:3, :3])))
    return {
        "whole": binary_metrics(np.isin(pred, (1, 2)), np.isin(truth, (1, 2)), voxel_volume),
        "core": binary_metrics(pred == 2, truth == 2, voxel_volume),
    }
