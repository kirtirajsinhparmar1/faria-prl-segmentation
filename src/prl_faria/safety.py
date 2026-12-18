from __future__ import annotations

import os
import shutil
from pathlib import Path

from .errors import SafetyError


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def assert_disjoint_roots(input_root: str | Path, output_root: str | Path) -> tuple[Path, Path]:
    source = validated_root(input_root)
    destination = Path(output_root).expanduser()
    if destination.exists():
        if destination.is_symlink():
            raise SafetyError("output root must not be a symbolic link")
        destination = validated_root(destination)
    else:
        destination = destination.parent.resolve(strict=True) / destination.name
    if _inside(source, destination) or _inside(destination, source):
        raise SafetyError("input and output roots must be disjoint")
    return source, destination


def validated_root(path: str | Path) -> Path:
    root = Path(path).expanduser()
    if root.is_symlink():
        raise SafetyError(f"root must not be a symbolic link: {root}")
    try:
        return root.resolve(strict=True)
    except FileNotFoundError as exc:
        raise SafetyError(f"root does not exist: {root}") from exc


def secure_path(root: str | Path, relative: str | Path, *, must_exist: bool = True) -> Path:
    base = validated_root(root)
    candidate_rel = Path(relative)
    if candidate_rel.is_absolute() or not candidate_rel.parts:
        raise SafetyError("manifest paths must be non-empty and relative to the approved root")
    if any(part in {"", ".", ".."} for part in candidate_rel.parts):
        raise SafetyError(f"unsafe relative path: {relative}")
    current = base
    for index, part in enumerate(candidate_rel.parts):
        current = current / part
        if current.is_symlink():
            raise SafetyError(f"symbolic links are not allowed in approved paths: {current}")
        if index < len(candidate_rel.parts) - 1 and not current.is_dir():
            raise SafetyError(f"parent directory is missing or not a directory: {current}")
    resolved = current.resolve(strict=must_exist)
    if not _inside(resolved, base):
        raise SafetyError(f"path escapes the approved root: {relative}")
    if must_exist and not resolved.is_file():
        raise SafetyError(f"approved input is not a regular file: {relative}")
    return resolved


def validate_io_roots(
    input_root: str | Path,
    output_root: str | Path,
    *,
    require_readonly_input: bool,
) -> tuple[Path, Path]:
    source, destination = assert_disjoint_roots(input_root, output_root)
    destination.mkdir(exist_ok=True)
    destination = validated_root(destination)
    if require_readonly_input:
        flags = os.statvfs(source).f_flag
        if not flags & getattr(os, "ST_RDONLY", 1):
            raise SafetyError("research inputs must be on an OS-enforced read-only filesystem")
    return source, destination


def ensure_free_space(directory: str | Path, reserve_gib: float, expected_bytes: int = 0) -> None:
    free = shutil.disk_usage(directory).free
    required = int(reserve_gib * (1024**3)) + max(0, expected_bytes)
    if free < required:
        raise SafetyError(
            f"insufficient free space at output location: need {required / 1024**3:.2f} GiB, "
            f"have {free / 1024**3:.2f} GiB"
        )


def safe_destination(root: str | Path, relative: str | Path) -> Path:
    base = validated_root(root)
    candidate_rel = Path(relative)
    if (
        candidate_rel.is_absolute()
        or not candidate_rel.parts
        or any(part in {"", ".", ".."} for part in candidate_rel.parts)
    ):
        raise SafetyError("output path must be a safe relative path")
    current = base
    for part in candidate_rel.parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise SafetyError(f"symbolic links are not allowed in output paths: {current}")
        current.mkdir(exist_ok=True)
        if not current.is_dir():
            raise SafetyError(f"output parent is not a directory: {current}")
    destination = current / candidate_rel.parts[-1]
    if destination.is_symlink():
        raise SafetyError(f"symbolic links are not allowed in output paths: {destination}")
    return destination
