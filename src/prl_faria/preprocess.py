from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np

from .config import RunConfig
from .errors import PRLError
from .geometry import PreparedExam, prepare_manifest_case
from .manifest import Case, Manifest
from .safety import assert_disjoint_roots, ensure_free_space, safe_destination, validate_io_roots


def _write_array(path: Path, values: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _metadata_path(case_dir: Path) -> Path:
    return case_dir / "metadata.json"


def save_prepared_exam(
    exam: PreparedExam,
    *,
    case: Case,
    manifest: Manifest,
    config: RunConfig,
    output_root: str | Path,
    split_fingerprint: str,
    minimum_free_gib: float,
) -> Path:
    destination = Path(output_root)
    required = exam.images.nbytes
    required += exam.label.nbytes if exam.label is not None else 0
    required += exam.label_native_on_qsm.nbytes if exam.label_native_on_qsm is not None else 0
    ensure_free_space(destination, minimum_free_gib, required)
    case_dir = Path(safe_destination(destination, Path(case.case_id) / "images.npy")).parent
    if case_dir.exists() and any(case_dir.iterdir()):
        raise PRLError(f"refusing to overwrite existing prepared case: {case.case_id}")
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_array(case_dir / "images.npy", exam.images.astype(np.float32, copy=False))
    if exam.label is not None:
        _write_array(case_dir / "label.npy", exam.label.astype(np.uint8, copy=False))
    if exam.label_native_on_qsm is not None:
        _write_array(
            case_dir / "native_label.npy", exam.label_native_on_qsm.astype(np.uint8, copy=False)
        )
    metadata = {
        "schema": "prl-faria-prepared/v1",
        "case_id": case.case_id,
        "subject_key": case.subject_key,
        "manifest_sha256": manifest.digest,
        "split_fingerprint": split_fingerprint,
        "spacing_profile": config.name,
        "spacing_mm_ras": list(config.spacing_mm_ras),
        "channel_order": ["qsm", "phase", "flair"],
        "phase_representation": case.phase_representation,
        "native_shape": list(exam.native_shape),
        "native_affine_mm": exam.native_affine_mm.tolist(),
        "working_shape": list(exam.working_shape),
        "working_affine_mm": exam.working_affine_mm.tolist(),
        "normalization": exam.normalization,
        "label_provenance": case.label_provenance,
        "label_outside_hierarchy_unobservable": exam.label_outside_hierarchy,
    }
    temp = _metadata_path(case_dir).with_name(".metadata.json.tmp")
    try:
        temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        os.replace(temp, _metadata_path(case_dir))
    finally:
        if temp.exists():
            temp.unlink()
    return case_dir


def load_prepared_exam(case_dir: str | Path) -> tuple[PreparedExam, dict]:
    directory = Path(case_dir)
    try:
        metadata = json.loads(_metadata_path(directory).read_text())
        if metadata.get("schema") != "prl-faria-prepared/v1":
            raise PRLError(f"unsupported prepared case schema: {directory}")
        images = np.load(directory / "images.npy", mmap_mode="r", allow_pickle=False)
        label_path, native_label_path = directory / "label.npy", directory / "native_label.npy"
        label = (
            np.load(label_path, mmap_mode="r", allow_pickle=False) if label_path.exists() else None
        )
        native_label = (
            np.load(native_label_path, mmap_mode="r", allow_pickle=False)
            if native_label_path.exists()
            else None
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise PRLError(f"prepared case is incomplete or unreadable: {directory}") from exc
    native_shape = tuple(metadata["native_shape"])
    working_shape = tuple(metadata["working_shape"])
    if images.shape != (3, *working_shape) or (label is not None and label.shape != working_shape):
        raise PRLError(f"prepared arrays do not match metadata: {directory}")
    header = nib.Nifti1Header()
    header.set_xyzt_units("mm")
    exam = PreparedExam(
        images=images,
        label=label,
        native_shape=native_shape,
        native_affine_mm=np.asarray(metadata["native_affine_mm"], dtype=np.float64),
        native_header=header,
        working_affine_mm=np.asarray(metadata["working_affine_mm"], dtype=np.float64),
        working_shape=working_shape,
        normalization=metadata["normalization"],
        label_native_on_qsm=native_label,
        label_outside_hierarchy=int(metadata.get("label_outside_hierarchy_unobservable", 0)),
    )
    return exam, metadata


def preprocess_cases(
    manifest: Manifest,
    cases: Iterable[Case],
    *,
    config: RunConfig,
    output_root: str | Path,
    split_fingerprint: str,
    minimum_free_gib: float,
    require_readonly_input: bool,
) -> list[Path]:
    image_root, output = validate_io_roots(
        manifest.root, output_root, require_readonly_input=require_readonly_input
    )
    for name, label_root in manifest.roots.items():
        if name != "input":
            label_root, _ = assert_disjoint_roots(label_root, output)
            if require_readonly_input:
                import os

                if not os.statvfs(label_root).f_flag & getattr(os, "ST_RDONLY", 1):
                    raise PRLError(f"research label root {name!r} must be OS-enforced read-only")
    prepared = []
    for case in cases:
        existing = output / case.case_id
        if existing.exists():
            try:
                metadata = json.loads(_metadata_path(existing).read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise PRLError(f"existing prepared case is incomplete: {case.case_id}") from exc
            expected = (
                manifest.digest,
                split_fingerprint,
                config.name,
                list(config.spacing_mm_ras),
            )
            found = (
                metadata.get("manifest_sha256"),
                metadata.get("split_fingerprint"),
                metadata.get("spacing_profile"),
                metadata.get("spacing_mm_ras"),
            )
            if found != expected:
                raise PRLError(
                    f"existing prepared case has incompatible provenance: {case.case_id}"
                )
            prepared.append(existing)
            continue
        exam = prepare_manifest_case(
            case,
            input_root=image_root,
            roots=manifest.roots,
            spacing_mm_ras=config.spacing_mm_ras,
        )
        prepared.append(
            save_prepared_exam(
                exam,
                case=case,
                manifest=manifest,
                config=config,
                output_root=output,
                split_fingerprint=split_fingerprint,
                minimum_free_gib=minimum_free_gib,
            )
        )
    return prepared


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
