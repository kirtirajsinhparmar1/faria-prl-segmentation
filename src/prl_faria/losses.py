from __future__ import annotations

import torch
import torch.nn.functional as F

from .errors import PRLError


def bce_soft_dice_loss(
    logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-5
) -> torch.Tensor:
    if logits.shape != targets.shape or logits.ndim != 5 or logits.shape[1] != 2:
        raise PRLError("loss expects matching [B,2,X,Y,Z] logits and targets")
    targets = targets.to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="mean")
    probabilities = torch.sigmoid(logits.float())
    truth = targets.float()
    dimensions = tuple(range(2, logits.ndim))
    intersection = (probabilities * truth).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + truth.sum(dim=dimensions)
    dice = (2 * intersection + smooth) / (denominator + smooth)
    return bce + (1 - dice.mean())
