from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to

from .errors import GeometryError, PRLError
from .geometry import PreparedExam
from .safety import safe_destination
from .targets import decode_regions


@dataclass(frozen=True)
class PadInfo:
    original_shape: tuple[int, int, int]
    before: tuple[int, int, int]


def _starts(length: int, patch: int, overlap: float) -> list[int]:
    if length <= patch:
        return [0]
    stride = max(1, int(round(patch * (1 - overlap))))
    last = length - patch
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def sliding_window_logits(
    model: torch.nn.Module,
    images: np.ndarray,
    *,
    patch_size: tuple[int, int, int],
    overlap: float = 0.5,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    values = np.asarray(images, dtype=np.float32)
    if values.ndim != 4 or values.shape[0] != 3 or not np.isfinite(values).all():
        raise PRLError("inference input must be finite channel-first [3,X,Y,Z]")
    if len(patch_size) != 3 or any(size < 1 for size in patch_size) or not 0 < overlap < 1:
        raise PRLError("patch size and sliding overlap are invalid")
    shape = tuple(int(n) for n in values.shape[1:])
    pad_total = tuple(max(0, patch - size) for size, patch in zip(shape, patch_size, strict=True))
    before = tuple(amount // 2 for amount in pad_total)
    after = tuple(amount - left for amount, left in zip(pad_total, before, strict=True))
    padded = np.pad(values, ((0, 0), *tuple(zip(before, after, strict=True))), mode="constant")
    padded_shape = tuple(int(n) for n in padded.shape[1:])
    sums = np.zeros((2, *padded_shape), dtype=np.float32)
    counts = np.zeros(padded_shape, dtype=np.uint16)
    axes = [
        _starts(size, patch, overlap) for size, patch in zip(padded_shape, patch_size, strict=True)
    ]
    model.eval()
    target_device = torch.device(device)
    with torch.inference_mode():
        for x in axes[0]:
            for y in axes[1]:
                for z in axes[2]:
                    region = (
                        slice(x, x + patch_size[0]),
                        slice(y, y + patch_size[1]),
                        slice(z, z + patch_size[2]),
                    )
                    patch = torch.from_numpy(padded[(slice(None), *region)][None]).to(target_device)
                    logits = model(patch)
                    if not isinstance(logits, torch.Tensor) or logits.shape != (1, 2, *patch_size):
                        raise PRLError("model must return raw logits shaped [1,2,*patch_size]")
                    if not torch.isfinite(logits).all():
                        raise PRLError("model produced non-finite logits")
                    sums[(slice(None), *region)] += logits[0].float().cpu().numpy()
                    counts[region] += 1
    if np.any(counts == 0):
        raise PRLError("sliding-window inference left uncovered voxels")
    averaged = sums / counts[None]
    unpad = tuple(slice(left, left + size) for left, size in zip(before, shape, strict=True))
    return averaged[(slice(None), *unpad)]


def restore_native_probabilities(exam: PreparedExam, working_logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(working_logits, dtype=np.float32)
    if logits.shape != (2, *exam.working_shape) or not np.isfinite(logits).all():
        raise GeometryError("working logits do not match the prepared exam grid")
    restored = np.empty((2, *exam.native_shape), dtype=np.float32)
    for region in range(2):
        source = nib.Nifti1Image(logits[region], exam.working_affine_mm)
        result = resample_from_to(
            source,
            (exam.native_shape, exam.native_affine_mm),
            order=1,
            mode="constant",
            cval=0,
        )
        restored[region] = np.asarray(result.dataobj, dtype=np.float32)
    probabilities = 1 / (1 + np.exp(-np.clip(restored, -80, 80)))
    if not np.isfinite(probabilities).all():
        raise GeometryError("native-grid probability restoration produced non-finite values")
    return probabilities


def write_prediction(
    labels: np.ndarray,
    *,
    affine_mm: np.ndarray,
    output_root: str | Path,
    relative_path: str | Path,
) -> Path:
    values = np.asarray(labels)
    if values.ndim != 3 or not np.isin(values, (0, 1, 2)).all():
        raise PRLError("prediction must be a 3D uint8 label map containing only 0, 1, 2")
    affine = np.asarray(affine_mm, dtype=np.float64)
    if (
        affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or abs(np.linalg.det(affine[:3, :3])) < 1e-10
    ):
        raise PRLError("prediction affine must be finite and invertible")
    destination = safe_destination(output_root, relative_path)
    if destination.exists():
        raise PRLError(f"refusing to overwrite existing prediction: {destination}")
    header = nib.Nifti1Header()
    header.set_data_dtype(np.uint8)
    header.set_xyzt_units("mm")
    image = nib.Nifti1Image(values.astype(np.uint8, copy=False), affine, header=header)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    temporary = destination.with_name(f".{destination.stem}.tmp.nii.gz")
    try:
        nib.save(image, str(temporary))
        os.link(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    try:
        check = nib.load(str(destination))
        reloaded = np.asarray(check.get_fdata(dtype=np.float32))
    except Exception as exc:
        raise GeometryError("saved prediction could not be reloaded") from exc
    if reloaded.shape != values.shape or not np.isin(reloaded, (0, 1, 2)).all():
        raise GeometryError("saved prediction failed shape or label-value verification")
    if check.get_data_dtype() != np.dtype(np.uint8):
        raise GeometryError("saved prediction is not uint8")
    if not np.allclose(check.affine, affine, atol=1e-5, rtol=0):
        raise GeometryError("saved prediction affine differs from the requested native affine")
    return destination


def predict_exam(
    model: torch.nn.Module,
    exam: PreparedExam,
    *,
    output_root: str | Path,
    relative_path: str | Path,
    patch_size: tuple[int, int, int],
    overlap: float = 0.5,
    threshold: float = 0.5,
    device: str | torch.device = "cpu",
) -> tuple[Path, int, np.ndarray]:
    logits = sliding_window_logits(
        model, exam.images, patch_size=patch_size, overlap=overlap, device=device
    )
    probabilities = restore_native_probabilities(exam, logits)
    labels, inconsistent = decode_regions(probabilities, threshold=threshold)
    path = write_prediction(
        labels,
        affine_mm=exam.native_affine_mm,
        output_root=output_root,
        relative_path=relative_path,
    )
    return path, inconsistent, labels
