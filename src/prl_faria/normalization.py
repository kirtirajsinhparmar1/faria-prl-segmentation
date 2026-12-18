from __future__ import annotations

import numpy as np


def normalize_channels(
    images: np.ndarray,
    *,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, list[dict[str, float | bool]]]:
    """Match gardening_tools volume_wise_znorm: one population Z-score per channel."""
    if images.ndim != 4 or images.shape[0] != 3:
        raise ValueError("images must have channel-first shape [3, X, Y, Z]")
    if not np.isfinite(images).all():
        raise ValueError("image contains non-finite values")
    result = np.empty(images.shape, dtype=np.float32)
    stats: list[dict[str, float | bool]] = []
    for channel in range(3):
        values = np.asarray(images[channel], dtype=np.float32)
        mean = float(values.mean(dtype=np.float32))
        std = float(values.std(dtype=np.float32, ddof=0))
        constant = not np.isfinite(std) or std < epsilon
        divisor = max(std, epsilon) if np.isfinite(std) else epsilon
        result[channel] = (values - mean) / divisor
        stats.append({"mean": mean, "std": std, "constant": constant})
    if not np.isfinite(result).all():
        raise ValueError("normalization produced non-finite values")
    return result, stats
