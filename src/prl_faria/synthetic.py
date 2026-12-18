from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np


def _save_nifti(values: np.ndarray, affine: np.ndarray, path: Path, *, categorical: bool) -> None:
    header = nib.Nifti1Header()
    header.set_xyzt_units("mm")
    header.set_data_dtype(np.uint8 if categorical else np.float32)
    image = nib.Nifti1Image(
        values.astype(np.uint8 if categorical else np.float32), affine, header=header
    )
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, str(path))


def _case_arrays(index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shape = (33, 35, 31)
    grid = np.indices(shape, dtype=np.float32)
    center = np.asarray(shape, dtype=np.float32)[:, None, None, None] / 2
    radius = sum(((grid[axis] - center[axis]) / (4 + axis)) ** 2 for axis in range(3))
    rng = np.random.default_rng(8200 + index)
    qsm = np.exp(-radius / 2) + 0.015 * grid[0] + rng.normal(0, 0.08, shape)
    phase = 0.6 * np.sin(grid[1] / 4) - 0.3 * np.cos(grid[2] / 5) + rng.normal(0, 0.04, shape)
    flair = 0.4 * np.exp(
        -sum(((grid[axis] - center[axis] + 2) / (7 + axis)) ** 2 for axis in range(3)) / 2
    )
    flair += rng.normal(0, 0.06, shape)
    core = radius < 0.55
    whole = radius < 1.35
    labels = np.zeros(shape, dtype=np.uint8)
    labels[whole] = 1
    labels[core] = 2
    return qsm.astype(np.float32), phase.astype(np.float32), flair.astype(np.float32), labels


def _synthetic_splits() -> dict:
    development = [f"synthetic-dev-{index:02d}" for index in range(31)]
    heldout = [f"synthetic-heldout-{index:02d}" for index in range(9)]
    folds = []
    validation_sets = [development[:7], *[development[7 + 6 * i : 13 + 6 * i] for i in range(4)]]
    for validation in validation_sets:
        validation_set = set(validation)
        folds.append({"train": sorted(set(development) - validation_set), "val": validation})
    return {"profile": "synthetic", "development": development, "test": heldout, "splits": folds}


def generate_synthetic_fixtures(output_root: str | Path) -> dict[str, str]:
    output = Path(output_root).expanduser()
    if output.exists():
        if any(output.iterdir()):
            raise FileExistsError(f"synthetic output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    images_root = output / "images"
    labels_root = output / "labels"
    images_root.mkdir(exist_ok=True)
    labels_root.mkdir(exist_ok=True)
    rotation = np.deg2rad(7)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.asarray(
        [
            [np.cos(rotation) * 0.8, -np.sin(rotation), 0],
            [np.sin(rotation) * 0.8, np.cos(rotation), 0],
            [0, 0, 1.4],
        ]
    )
    affine[:3, 3] = (14, -21, 6)
    cases = []
    for index in range(2):
        case_id = f"synthetic-case-{index:03d}"
        qsm, phase, flair, labels = _case_arrays(index)
        case_dir = images_root / case_id
        (case_dir / "std" / "qsm").mkdir(parents=True)
        (case_dir / "std" / "phase").mkdir(parents=True)
        (case_dir / "aligned").mkdir(parents=True)
        paths = {
            "qsm": f"{case_id}/std/qsm/qsm.nii.gz",
            "phase": f"{case_id}/std/phase/phase.nii.gz",
            "flair": f"{case_id}/aligned/flair_low_to_magnitude.nii.gz",
        }
        for key, data in (("qsm", qsm), ("phase", phase), ("flair", flair)):
            _save_nifti(data, affine, images_root / paths[key], categorical=False)
        labeled = index == 0
        label_path = None
        if labeled:
            label_path = f"{case_id}/prls_rim_core.nii.gz"
            label_file = labels_root / label_path
            label_file.parent.mkdir(parents=True, exist_ok=True)
            _save_nifti(labels, affine, label_file, categorical=True)
        cases.append(
            {
                "case_id": case_id,
                "subject_key": f"synthetic-subject-{index:03d}",
                "exam": f"synthetic-exam-{index:03d}",
                "images": paths,
                "label": {"root": "labels", "path": label_path} if labeled else None,
                "label_provenance": "generated synthetic integer labels" if labeled else None,
                "phase_representation": "continuous_processed",
            }
        )
    manifest = {
        "schema": "prl-faria-manifest/v1",
        "profile": "synthetic",
        "root": "images",
        "roots": {"labels": "labels"},
        "cases": cases,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (output / "synthetic_splits.json").write_text(json.dumps(_synthetic_splits(), indent=2) + "\n")
    return {
        "root": str(output),
        "manifest": str(output / "manifest.json"),
        "splits": str(output / "synthetic_splits.json"),
    }
