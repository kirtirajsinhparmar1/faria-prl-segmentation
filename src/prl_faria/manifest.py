from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import PRLError, SplitError

CHANNELS = ("qsm", "phase", "flair")
MANIFEST_SCHEMA = "prl-faria-manifest/v1"


@dataclass(frozen=True)
class Case:
    case_id: str
    subject_key: str
    exam: str
    images: dict[str, str]
    label: str | None
    label_root: str | None
    label_provenance: str | None
    phase_representation: str


@dataclass(frozen=True)
class Manifest:
    profile: str
    root: Path
    roots: dict[str, Path]
    cases: dict[str, Case]
    digest: str


def load_manifest(path: str | Path, *, profile: str) -> Manifest:
    manifest_path = Path(path)
    raw = manifest_path.read_bytes()
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PRLError(f"invalid manifest JSON: {manifest_path}") from exc
    if not isinstance(payload, dict):
        raise PRLError("manifest root must be a JSON object")
    if payload.get("schema") != MANIFEST_SCHEMA:
        raise PRLError(f"manifest schema must be {MANIFEST_SCHEMA!r}")
    if payload.get("profile") != profile:
        raise PRLError(f"manifest profile {payload.get('profile')!r} does not match {profile!r}")
    root_value = payload.get("root")
    if not isinstance(root_value, str) or not root_value:
        raise PRLError("manifest root must be a non-empty path")
    root_path = Path(root_value).expanduser()
    root = root_path if root_path.is_absolute() else manifest_path.parent / root_path
    root = Path(os.path.abspath(root))
    roots = {"input": root}
    raw_roots = payload.get("roots", {})
    if not isinstance(raw_roots, dict) or any(
        not isinstance(name, str)
        or not name
        or name == "input"
        or not isinstance(value, str)
        or not value
        for name, value in raw_roots.items()
    ):
        raise PRLError("manifest roots must map non-empty names to non-empty paths")
    for name, value in raw_roots.items():
        named_path = Path(value).expanduser()
        roots[name] = Path(
            os.path.abspath(
                named_path if named_path.is_absolute() else manifest_path.parent / named_path
            )
        )
    cases: dict[str, Case] = {}
    case_items = payload.get("cases")
    if not isinstance(case_items, list):
        raise PRLError("manifest cases must be a list")
    for item in case_items:
        if not isinstance(item, dict):
            raise PRLError("each manifest case must be an object")
        case_id = item.get("case_id")
        subject = item.get("subject_key")
        images = item.get("images")
        if (
            not isinstance(case_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", case_id)
            or case_id in cases
        ):
            raise PRLError(f"missing or duplicate case_id: {case_id!r}")
        if not isinstance(subject, str) or not subject or subject in {".", ".."}:
            raise PRLError(f"case {case_id!r} has no subject grouping key")
        exam = item.get("exam")
        if not isinstance(exam, str) or not exam:
            raise PRLError(f"case {case_id!r} needs an explicit exam identifier")
        if not isinstance(images, dict) or set(images) != set(CHANNELS):
            raise PRLError(f"case {case_id!r} must map exactly qsm, phase, and flair paths")
        if any(not isinstance(v, str) or not v for v in images.values()):
            raise PRLError(f"case {case_id!r} has an empty image path")
        label_value = item.get("label")
        label_root = None
        if isinstance(label_value, dict):
            if set(label_value) != {"root", "path"}:
                raise PRLError(f"case {case_id!r} label mapping must contain root and path")
            label_root = label_value["root"]
            label = label_value["path"]
            if (
                not isinstance(label_root, str)
                or not label_root
                or not isinstance(label, str)
                or not label
            ):
                raise PRLError(f"case {case_id!r} label root and path must be non-empty strings")
        else:
            label, label_root = label_value, "input"
        provenance = item.get("label_provenance")
        if label is not None and (
            not isinstance(label, str)
            or not label
            or not isinstance(label_root, str)
            or label_root not in roots
            or not isinstance(provenance, str)
            or not provenance
        ):
            raise PRLError(f"labeled case {case_id!r} needs explicit label provenance")
        phase_repr = item.get("phase_representation")
        if not isinstance(phase_repr, str) or phase_repr not in {
            "continuous_processed",
            "unwrapped_confirmed",
        }:
            raise PRLError(
                f"case {case_id!r} needs continuous or confirmed unwrapped phase; "
                "wrapped phase is rejected"
            )
        cases[case_id] = Case(
            case_id=case_id,
            subject_key=subject,
            exam=exam,
            images=dict(images),
            label=label,
            label_root=label_root if label is not None else None,
            label_provenance=provenance,
            phase_representation=phase_repr,
        )
    if not cases:
        raise PRLError("manifest contains no cases")
    return Manifest(
        profile=profile, root=root, roots=roots, cases=cases, digest=hashlib.sha256(raw).hexdigest()
    )


def redact_manifest_summary(manifest: Manifest) -> dict[str, Any]:
    return {
        "profile": manifest.profile,
        "case_count": len(manifest.cases),
        "labeled_count": sum(case.label is not None for case in manifest.cases.values()),
        "manifest_sha256": manifest.digest,
        "root": "<redacted>",
    }


def _read_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitError(f"cannot read split metadata: {path}") from exc


def _file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _folds(payload: Any) -> list[dict[str, list[str]]]:
    folds = payload.get("splits") if isinstance(payload, dict) else payload
    if not isinstance(folds, list) or len(folds) != 5:
        raise SplitError("the research split must contain exactly five folds")
    result = []
    for number, fold in enumerate(folds):
        if (
            not isinstance(fold, dict)
            or not isinstance(fold.get("train"), list)
            or not isinstance(fold.get("val"), list)
        ):
            raise SplitError(f"fold {number} must contain train and val lists")
        train, val = fold["train"], fold["val"]
        if any(not isinstance(x, str) for x in train + val):
            raise SplitError(f"fold {number} contains non-string membership")
        if len(set(train)) != len(train) or len(set(val)) != len(val):
            raise SplitError(f"fold {number} contains duplicate membership")
        result.append({"train": train, "val": val})
    return result


def validate_research_splits(
    split_path: str | Path,
    membership_path: str | Path,
    *,
    case_to_subject: dict[str, str] | None = None,
    second_split_path: str | Path | None = None,
    protocol_lock_path: str | Path | None = None,
) -> tuple[list[dict[str, set[str]]], str]:
    if second_split_path is None or protocol_lock_path is None:
        raise SplitError(
            "research validation requires both split files and a reviewed protocol lock"
        )
    split_payload = _read_json(split_path)
    raw_folds = _folds(split_payload)
    second_payload = _read_json(second_split_path)
    second = _folds(second_payload)

    def canonical(folds):
        return [{"train": sorted(fold["train"]), "val": sorted(fold["val"])} for fold in folds]

    if canonical(raw_folds) != canonical(second):
        raise SplitError("raw and preprocessed split files disagree")
    membership = _read_json(membership_path)
    if not isinstance(membership, dict):
        raise SplitError("membership metadata must be an object")
    development = membership.get("development")
    test = membership.get("test")
    if not isinstance(development, list) or not isinstance(test, list):
        raise SplitError("membership metadata must provide development and test lists")
    if any(not isinstance(x, str) for x in development + test):
        raise SplitError("membership contains non-string IDs")
    dev, heldout = set(development), set(test)
    if len(dev) != 31 or len(heldout) != 9:
        raise SplitError("Dataset501 membership must be 31 development and 9 held-out subjects")
    if len(dev) != len(development) or len(heldout) != len(test) or dev & heldout:
        raise SplitError("development/test membership has duplicates or overlap")
    lock = _read_json(protocol_lock_path)
    if not isinstance(lock, dict) or lock.get("schema") != "prl-faria-protocol-lock/v1":
        raise SplitError("protocol lock must use schema prl-faria-protocol-lock/v1")
    if lock.get("dataset") != "Dataset501_PRL":
        raise SplitError("research commands require the approved Dataset501_PRL protocol lock")
    expected_hashes = {
        "membership_sha256": _file_sha256(membership_path),
        "raw_splits_sha256": _file_sha256(split_path),
        "preprocessed_splits_sha256": _file_sha256(second_split_path),
    }
    for key, digest in expected_hashes.items():
        if lock.get(key) != digest:
            raise SplitError(
                f"protocol lock does not match {key}; review and relock the approved source files"
            )

    def groups(ids: list[str]) -> set[str]:
        return {case_to_subject.get(value, value) if case_to_subject else value for value in ids}

    normalized: list[dict[str, set[str]]] = []
    validation_counts = {subject: 0 for subject in dev}
    for number, fold in enumerate(raw_folds):
        train, val = groups(fold["train"]), groups(fold["val"])
        if train & val:
            raise SplitError(f"fold {number} has a subject in both train and validation")
        if train & heldout or val & heldout:
            raise SplitError(f"fold {number} overlaps held-out subjects")
        if val - dev or train - dev:
            raise SplitError(f"fold {number} contains an unexpected subject")
        expected_val_size = 7 if number == 0 else 6
        if len(val) != expected_val_size:
            raise SplitError(
                f"fold {number} has {len(val)} validation subjects, expected {expected_val_size}"
            )
        if train != dev - val:
            raise SplitError(f"fold {number} training set is not the development complement")
        for subject in val:
            validation_counts[subject] += 1
        normalized.append({"train": train, "val": val})
    if any(count != 1 for count in validation_counts.values()):
        raise SplitError(
            "the five validation folds must cover each development subject exactly once"
        )
    fingerprint_source = json.dumps(
        {
            "dev": sorted(dev),
            "test": sorted(heldout),
            "folds": [{"train": sorted(f["train"]), "val": sorted(f["val"])} for f in normalized],
        },
        sort_keys=True,
    ).encode()
    return normalized, hashlib.sha256(fingerprint_source).hexdigest()


def validate_synthetic_splits(path: str | Path) -> list[dict[str, set[str]]]:
    payload = _read_json(path)
    if not isinstance(payload, dict) or payload.get("profile") != "synthetic":
        raise SplitError("synthetic split fixture must declare profile='synthetic'")
    development, heldout = payload.get("development"), payload.get("test")
    if not isinstance(development, list) or not isinstance(heldout, list):
        raise SplitError("synthetic split fixture must provide development and test lists")
    if any(not isinstance(value, str) for value in development + heldout):
        raise SplitError("synthetic split fixture membership must contain string IDs")
    dev, test = set(development), set(heldout)
    if len(dev) != len(development) or len(test) != len(heldout):
        raise SplitError("synthetic split fixture contains duplicate membership")
    if len(dev) != 31 or len(test) != 9 or dev & test:
        raise SplitError("synthetic split fixture must have disjoint 31/9 metadata membership")
    folds = _folds(payload)
    if len(folds) != 5:
        raise SplitError("synthetic fixture needs five folds")
    result = []
    counts = {x: 0 for x in dev}
    for index, fold in enumerate(folds):
        if any(not isinstance(value, str) for key in ("train", "val") for value in fold[key]):
            raise SplitError(f"synthetic fold {index} contains non-string membership")
        train, val = set(fold["train"]), set(fold["val"])
        if len(train) != len(fold["train"]) or len(val) != len(fold["val"]):
            raise SplitError(f"synthetic fold {index} contains duplicate membership")
        if train & val or train & test or val & test:
            raise SplitError(f"synthetic fold {index} overlaps")
        if train != dev - val:
            raise SplitError(
                f"synthetic fold {index} training set is not the development complement"
            )
        if len(val) != (7 if index == 0 else 6):
            raise SplitError(f"synthetic fold {index} has an unexpected validation size")
        for subject in val:
            counts[subject] += 1
        result.append({"train": train, "val": val})
    if any(count != 1 for count in counts.values()):
        raise SplitError("synthetic validation folds must cover development exactly once")
    return result


def select_fold_cases(
    manifest: Manifest, fold: dict[str, set[str]]
) -> tuple[list[Case], list[Case]]:
    """Return only development cases; held-out paths are never resolved or opened here."""
    by_subject = {case.subject_key for case in manifest.cases.values()}
    if fold["train"] - by_subject or fold["val"] - by_subject:
        raise SplitError("fold references subjects missing from the manifest")
    train = [case for case in manifest.cases.values() if case.subject_key in fold["train"]]
    val = [case for case in manifest.cases.values() if case.subject_key in fold["val"]]
    if not train or not val:
        raise SplitError("selected fold has an empty train or validation partition")
    if {case.subject_key for case in train} & {case.subject_key for case in val}:
        raise SplitError("case grouping leaked subjects across train and validation")
    return train, val
