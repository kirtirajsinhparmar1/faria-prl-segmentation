from __future__ import annotations

import numpy as np
import torch

from .errors import PRLError


def regions_from_labels(labels: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Make overlapping whole/core channels from the source's disjoint 0/1/2 labels."""
    if isinstance(labels, torch.Tensor):
        if labels.ndim == 5 and labels.shape[1] == 1:
            labels = labels[:, 0]
        if labels.ndim not in {3, 4}:
            raise PRLError("labels must have shape [X,Y,Z], [B,X,Y,Z], or [B,1,X,Y,Z]")
        if torch.any((labels != 0) & (labels != 1) & (labels != 2)):
            raise PRLError("labels contain values outside 0, 1, 2")
        return torch.stack(((labels == 1) | (labels == 2), labels == 2), dim=1).float()
    values = np.asarray(labels)
    if values.ndim == 5 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim not in {3, 4}:
        raise PRLError("labels must have shape [X,Y,Z], [B,X,Y,Z], or [B,1,X,Y,Z]")
    if not np.isin(values, (0, 1, 2)).all():
        raise PRLError("labels contain values outside 0, 1, 2")
    return np.stack(((values == 1) | (values == 2), values == 2), axis=1).astype(np.float32)


def decode_regions(
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> tuple[np.ndarray, int]:
    values = np.asarray(probabilities)
    if values.ndim != 4 or values.shape[0] != 2:
        raise PRLError("region probabilities must have shape [2,X,Y,Z]")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise PRLError("region probabilities must be finite and within [0,1]")
    whole = values[0] > threshold
    core = values[1] > threshold
    inconsistent = int(np.count_nonzero(core & ~whole))
    labels = np.zeros(values.shape[1:], dtype=np.uint8)
    labels[whole] = 1
    labels[core] = 2
    return labels, inconsistent
