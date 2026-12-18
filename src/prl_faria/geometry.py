from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from .errors import GeometryError
from .manifest import Case
from .normalization import normalize_channels
from .safety import secure_path

ALIGNMENT_TOLERANCE_MM = 0.05
IMAGE_ORDER = 3
LABEL_ORDER = 0


@dataclass(frozen=True)
class Volume:
    data: np.ndarray
    affine_mm: np.ndarray
    header: nib.Nifti1Header
    shape: tuple[int, int, int]
    source: str


@dataclass(frozen=True)
class PreparedExam:
    images: np.ndarray
    label: np.ndarray | None
    native_shape: tuple[int, int, int]
    native_affine_mm: np.ndarray
    native_header: nib.Nifti1Header
    working_affine_mm: np.ndarray
    working_shape: tuple[int, int, int]
    normalization: list[dict[str, float | bool]]
    label_native_on_qsm: np.ndarray | None
    label_outside_hierarchy: int

    @property
    def working_to_native_voxels(self) -> np.ndarray:
        return np.linalg.inv(self.native_affine_mm) @ self.working_affine_mm


def _spatial_scale(header: nib.Nifti1Header) -> float:
    unit = header.get_xyzt_units()[0]
    scales = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}
    if unit not in scales:
        raise GeometryError(f"spatial unit must be mm, meter, or micron; found {unit!r}")
    return scales[unit]


def _voxel_edge_corners(shape: tuple[int, int, int]) -> np.ndarray:
    return np.asarray(list(product(*[(-0.5, n - 0.5) for n in shape])), dtype=np.float64)


def _world_corners(shape: tuple[int, int, int], affine: np.ndarray) -> np.ndarray:
    voxel = _voxel_edge_corners(shape)
    return (affine[:3, :3] @ voxel.T + affine[:3, 3:4]).T


def _sorted_corners(corners: np.ndarray) -> np.ndarray:
    order = np.lexsort((corners[:, 2], corners[:, 1], corners[:, 0]))
    return corners[order]


def load_nifti(path: str | Path, *, categorical: bool = False) -> Volume:
    try:
        image = nib.load(str(path))
    except Exception as exc:
        raise GeometryError(f"cannot read NIfTI input: {path}") from exc
    if len(image.shape) != 3 or any(int(n) < 1 for n in image.shape):
        raise GeometryError(f"NIfTI must be non-empty and three-dimensional: {path}")
    if not isinstance(image, nib.Nifti1Image):
        raise GeometryError(f"only NIfTI-1 inputs are supported: {path}")
    data = np.asarray(image.get_fdata(dtype=np.float32), dtype=np.float32)
    if not np.isfinite(data).all():
        raise GeometryError(f"NIfTI contains NaN or infinity: {path}")
    affine = np.asarray(image.affine, dtype=np.float64).copy()
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise GeometryError(f"NIfTI affine is not finite 4×4: {path}")
    if abs(np.linalg.det(affine[:3, :3])) < 1e-10:
        raise GeometryError(f"NIfTI affine is singular: {path}")
    scale = _spatial_scale(image.header)
    affine[:3, :] *= scale
    zooms = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(zooms).all() or np.any(zooms <= 0):
        raise GeometryError(f"NIfTI spacing must be positive and finite: {path}")

    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    if qcode and scode:
        qform = np.asarray(qform, dtype=np.float64)
        sform = np.asarray(sform, dtype=np.float64)
        qform[:3, :] *= scale
        sform[:3, :] *= scale
        qcorners = _world_corners(tuple(image.shape), qform)
        scorners = _world_corners(tuple(image.shape), sform)
        delta = np.max(np.abs(qcorners - scorners))
        if delta > ALIGNMENT_TOLERANCE_MM:
            raise GeometryError(
                f"qform and sform disagree by {delta:.4f} mm (tolerance "
                f"{ALIGNMENT_TOLERANCE_MM:.2f} mm): {path}"
            )
    if categorical:
        rounded = np.rint(data)
        if np.any(np.abs(data - rounded) > 1e-5):
            raise GeometryError(f"categorical label contains fractional values: {path}")
        values = set(np.unique(rounded).astype(int).tolist())
        if values - {0, 1, 2}:
            raise GeometryError(f"label contains values outside 0, 1, 2: {sorted(values)}")
        data = rounded.astype(np.uint8)
    header = image.header.copy()
    return Volume(data, affine, header, tuple(int(n) for n in image.shape), str(path))


def assert_same_physical_coverage(
    reference: Volume, other: Volume, *, tolerance_mm: float = ALIGNMENT_TOLERANCE_MM
) -> None:
    first = _sorted_corners(_world_corners(reference.shape, reference.affine_mm))
    second = _sorted_corners(_world_corners(other.shape, other.affine_mm))
    delta = float(np.max(np.abs(first - second)))
    if delta > tolerance_mm:
        raise GeometryError(
            f"physical field of view differs by {delta:.4f} mm "
            f"(tolerance {tolerance_mm:.2f} mm): {other.source}"
        )


def compute_target_grid(
    shape: tuple[int, int, int],
    affine_mm: np.ndarray,
    spacing_mm_ras: tuple[float, float, float],
) -> tuple[tuple[int, int, int], np.ndarray]:
    """Keep the RAS input basis and edge coverage, with the first center half a voxel inward."""
    linear = np.asarray(affine_mm[:3, :3], dtype=np.float64)
    source_spacing = np.linalg.norm(linear, axis=0)
    direction = linear / source_spacing
    if abs(np.linalg.det(direction)) < 1e-8:
        raise GeometryError("cannot derive target grid from a singular orientation")
    corners = _world_corners(shape, affine_mm)
    coordinates = np.linalg.solve(direction, corners.T).T
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    spacing = np.asarray(spacing_mm_ras, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise GeometryError("target spacing must contain three positive millimetre values")
    lengths = high - low
    out_shape = np.maximum(1, np.ceil(lengths / spacing - 1e-8).astype(np.int64))
    target_affine = np.eye(4, dtype=np.float64)
    target_affine[:3, :3] = direction @ np.diag(spacing)
    target_affine[:3, 3] = direction @ (low + spacing / 2)
    return tuple(int(n) for n in out_shape), target_affine


def _canonical(volume: Volume) -> tuple[np.ndarray, np.ndarray]:
    image = nib.Nifti1Image(volume.data, volume.affine_mm)
    canonical = nib.as_closest_canonical(image)
    return np.asarray(canonical.dataobj), canonical.affine


def _resample(
    data: np.ndarray,
    affine: np.ndarray,
    target_shape: tuple[int, int, int],
    target_affine: np.ndarray,
    *,
    order: int,
    categorical: bool,
) -> np.ndarray:
    if data.shape == target_shape and np.allclose(affine, target_affine, atol=1e-7, rtol=0):
        return np.asarray(data, dtype=np.uint8 if categorical else np.float32)
    image = nib.Nifti1Image(np.asarray(data), affine)
    result = resample_from_to(
        image, (target_shape, target_affine), order=order, mode="constant", cval=0
    )
    values = np.asarray(result.dataobj)
    if categorical:
        values = np.rint(values).astype(np.uint8)
        if set(np.unique(values).tolist()) - {0, 1, 2}:
            raise GeometryError("nearest-neighbor label resampling introduced an unknown value")
        return values
    return np.asarray(values, dtype=np.float32)


def prepare_exam(
    case: Case,
    *,
    input_root: str | Path,
    label_roots: dict[str, str | Path] | None,
    spacing_mm_ras: tuple[float, float, float],
    allow_constant_channels: bool = False,
) -> PreparedExam:
    if case.phase_representation == "wrapped_radians":
        raise GeometryError(
            "wrapped phase is blocked until a validated sine/cosine interpolation protocol exists"
        )
    channels = [
        load_nifti(secure_path(input_root, case.images[key])) for key in ("qsm", "phase", "flair")
    ]
    reference = channels[0]
    for channel in channels[1:]:
        assert_same_physical_coverage(reference, channel)
    label_volume = None
    if case.label is not None:
        roots = {"input": input_root, **(label_roots or {})}
        if case.label_root not in roots:
            raise GeometryError(f"label root {case.label_root!r} was not explicitly mapped")
        label_volume = load_nifti(
            secure_path(roots[case.label_root], case.label),
            categorical=True,
        )
        assert_same_physical_coverage(reference, label_volume)

    canonical = [_canonical(volume) for volume in channels]
    qsm_data, qsm_affine = canonical[0]
    working_shape, working_affine = compute_target_grid(
        tuple(qsm_data.shape), qsm_affine, spacing_mm_ras
    )
    working = [
        _resample(data, affine, working_shape, working_affine, order=IMAGE_ORDER, categorical=False)
        for data, affine in canonical
    ]
    normalized, stats = normalize_channels(np.stack(working, axis=0))
    if not allow_constant_channels and any(row["constant"] for row in stats):
        names = [("qsm", "phase", "flair")[i] for i, row in enumerate(stats) if row["constant"]]
        raise GeometryError(f"constant modality must be reviewed before research training: {names}")
    working_label = None
    label_native_on_qsm = None
    outside = 0
    if label_volume is not None:
        label_data, label_affine = _canonical(label_volume)
        working_label = _resample(
            label_data,
            label_affine,
            working_shape,
            working_affine,
            order=LABEL_ORDER,
            categorical=True,
        )
        label_native_on_qsm = _resample(
            label_volume.data,
            label_volume.affine_mm,
            reference.shape,
            reference.affine_mm,
            order=LABEL_ORDER,
            categorical=True,
        )
        # Single-valued source labels cannot encode overlapping-region hierarchy violations.
        outside = 0
    return PreparedExam(
        images=normalized,
        label=working_label,
        native_shape=reference.shape,
        native_affine_mm=reference.affine_mm.copy(),
        native_header=reference.header.copy(),
        working_affine_mm=working_affine,
        working_shape=working_shape,
        normalization=stats,
        label_native_on_qsm=label_native_on_qsm,
        label_outside_hierarchy=outside,
    )


def prepare_manifest_case(
    case: Case,
    *,
    input_root: str | Path,
    roots: dict[str, str | Path],
    spacing_mm_ras: tuple[float, float, float],
    allow_constant_channels: bool = False,
) -> PreparedExam:
    return prepare_exam(
        case,
        input_root=input_root,
        label_roots={name: path for name, path in roots.items() if name != "input"},
        spacing_mm_ras=spacing_mm_ras,
        allow_constant_channels=allow_constant_channels,
    )
