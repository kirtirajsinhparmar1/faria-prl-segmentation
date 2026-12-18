from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .errors import PRLError, SplitError


def aggregate_oof_validation(
    run_directories: list[str | Path],
    folds: list[dict[str, set[str]]],
    *,
    split_fingerprint: str,
) -> dict[str, Any]:
    if len(run_directories) != 5 or len(folds) != 5:
        raise SplitError("OOF aggregation requires all five fold runs")
    fold_rows = []
    subject_rows: dict[str, dict[str, float | None]] = {}
    manifest_hash = None
    for fold_number, (directory, fold) in enumerate(zip(run_directories, folds, strict=True)):
        try:
            run = json.loads((Path(directory) / "run_record.json").read_text())
            validation = json.loads((Path(directory) / "best_validation.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise PRLError(
                f"fold {fold_number} is missing valid run or best-validation metadata"
            ) from exc
        metadata = run.get("run_metadata", {})
        if (
            metadata.get("fold_number") != fold_number
            or metadata.get("split_fingerprint") != split_fingerprint
            or validation.get("split_fingerprint") != split_fingerprint
            or validation.get("fold_number") != fold_number
            or validation.get("schema") != "prl-faria-validation/v1"
        ):
            raise SplitError(
                f"fold {fold_number} run does not match the approved development split"
            )
        if manifest_hash is None:
            manifest_hash = metadata.get("manifest_sha256")
        if not isinstance(manifest_hash, str) or metadata.get("manifest_sha256") != manifest_hash:
            raise SplitError("fold runs were trained from different manifests")
        rows = validation.get("cases")
        if not isinstance(rows, list):
            raise PRLError(f"fold {fold_number} has no case-level validation results")
        by_subject: dict[str, dict[str, float | None]] = {}
        for row in rows:
            subject = row.get("subject_key")
            regions = row.get("regions")
            if (
                not isinstance(subject, str)
                or not isinstance(regions, dict)
                or subject in by_subject
            ):
                raise SplitError(
                    f"fold {fold_number} has a missing or duplicate validation subject"
                )
            if subject not in fold["val"]:
                raise SplitError(f"fold {fold_number} validation contains a non-validation subject")
            parsed = {}
            for name in ("whole", "core"):
                metric = regions.get(name)
                score = metric.get("dice") if isinstance(metric, dict) else None
                if score is not None and (
                    not isinstance(score, (int, float))
                    or not np.isfinite(score)
                    or not 0 <= score <= 1
                ):
                    raise PRLError(f"fold {fold_number} has an invalid {name} Dice value")
                parsed[name] = float(score) if score is not None else None
            by_subject[subject] = parsed
        if set(by_subject) != fold["val"]:
            raise SplitError(f"fold {fold_number} validation does not cover its exact subject set")
        if any(subject in subject_rows for subject in by_subject):
            raise SplitError("a development subject has more than one out-of-fold prediction")
        subject_rows.update(by_subject)

        region_means = {}
        undefined_counts = {}
        for name in ("whole", "core"):
            values = [row[name] for row in by_subject.values() if row[name] is not None]
            region_means[name] = float(np.mean(values)) if values else None
            undefined_counts[name] = len(by_subject) - len(values)
        defined_regions = [value for value in region_means.values() if value is not None]
        fold_rows.append(
            {
                "fold": fold_number,
                "validation_subject_count": len(by_subject),
                "region_mean_dice": region_means,
                "undefined_subject_counts": undefined_counts,
                "foreground_mean_dice": float(np.mean(defined_regions))
                if defined_regions
                else None,
            }
        )
    if set(subject_rows) != set().union(*(fold["val"] for fold in folds)):
        raise SplitError("out-of-fold predictions do not cover development exactly once")

    all_fold_means = [
        row["foreground_mean_dice"] for row in fold_rows if row["foreground_mean_dice"] is not None
    ]
    oof_regions = {}
    for name in ("whole", "core"):
        values = [row[name] for row in subject_rows.values() if row[name] is not None]
        oof_regions[name] = {
            "mean_dice": float(np.mean(values)) if values else None,
            "undefined_subject_count": len(subject_rows) - len(values),
        }
    oof_values = [
        value["mean_dice"] for value in oof_regions.values() if value["mean_dice"] is not None
    ]
    return {
        "schema": "prl-faria-oof/v1",
        "manifest_sha256": manifest_hash,
        "split_fingerprint": split_fingerprint,
        "folds": fold_rows,
        "unweighted_mean_across_five_folds": float(np.mean(all_fold_means))
        if len(all_fold_means) == 5
        else None,
        "subject_level_oof": {
            "subject_count": len(subject_rows),
            "region_mean_dice": oof_regions,
            "foreground_mean_dice": float(np.mean(oof_values)) if oof_values else None,
        },
    }
