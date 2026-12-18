from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nibabel.processing import resample_from_to

from .checkpoint import atomic_torch_save, audit_encoder_checkpoint, load_full_model
from .config import RunConfig, load_config
from .errors import PRLError, SplitError
from .evaluation import aggregate_oof_validation
from .geometry import assert_same_physical_coverage, load_nifti, prepare_manifest_case
from .inference import (
    predict_exam,
    restore_native_probabilities,
    sliding_window_logits,
    write_prediction,
)
from .losses import bce_soft_dice_loss
from .manifest import (
    Manifest,
    load_manifest,
    redact_manifest_summary,
    select_fold_cases,
    validate_research_splits,
    validate_synthetic_splits,
)
from .metrics import label_metrics
from .model import build_research_model
from .preprocess import load_prepared_exam, preprocess_cases, sha256_file
from .safety import assert_disjoint_roots, secure_path, validate_io_roots
from .synthetic import generate_synthetic_fixtures
from .targets import decode_regions, regions_from_labels
from .training import _evaluate_cases, train_fold

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _private_path(value: str | Path) -> Path:
    local_root = PROJECT_ROOT / ".local"
    if local_root.is_symlink():
        raise PRLError(".local must not be a symbolic link")
    local_root.mkdir(exist_ok=True)
    root = local_root.resolve(strict=True)
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate = Path(os.path.abspath(candidate))
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise PRLError(
            "generated data and run outputs must stay inside this project's .local directory"
        ) from exc
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise PRLError(f"private output path contains a symbolic link: {current}")
    return candidate


def _private_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, payload: Any) -> None:
    _private_parent(path)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _research_context(args: argparse.Namespace) -> tuple[Manifest, list[dict[str, set[str]]], str]:
    manifest = load_manifest(args.manifest, profile="research")
    case_to_subject = {case.case_id: case.subject_key for case in manifest.cases.values()}
    folds, fingerprint = validate_research_splits(
        args.raw_splits,
        args.membership,
        case_to_subject=case_to_subject,
        second_split_path=args.preprocessed_splits,
        protocol_lock_path=args.protocol_lock,
    )
    return manifest, folds, fingerprint


def _read_only_roots(manifest: Manifest, output_root: Path) -> None:
    validate_io_roots(manifest.root, output_root, require_readonly_input=True)
    for name, root in manifest.roots.items():
        if name == "input":
            continue
        source, _ = assert_disjoint_roots(root, output_root)
        if not os.statvfs(source).f_flag & getattr(os, "ST_RDONLY", 1):
            raise PRLError(
                f"research input root {name!r} must be on an OS-enforced read-only filesystem"
            )


def _research_config(spacing: str, initialization: str = "random") -> RunConfig:
    config = load_config(spacing, initialization, profile="research")
    if config.profile != "research":
        raise PRLError("this command requires a research A or B configuration")
    return config


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _validate_final_eval_locks(
    evaluation_lock: Any,
    method_lock: Any,
    *,
    protocol_lock_sha256: str,
    split_fingerprint: str,
    checkpoint_sha256: dict[str, str],
    method_lock_sha256: str,
    config: RunConfig,
) -> None:
    config_sha256 = _canonical_sha256(asdict(config))
    if (
        not isinstance(method_lock, dict)
        or method_lock.get("schema") != "prl-faria-method-lock/v1"
        or method_lock.get("dataset") != "Dataset501_PRL"
        or method_lock.get("protocol_lock_sha256") != protocol_lock_sha256
        or method_lock.get("split_fingerprint") != split_fingerprint
        or method_lock.get("config_sha256") != config_sha256
        or method_lock.get("initialization") != config.initialization
        or method_lock.get("aggregation") != "mean_logits_before_sigmoid"
        or method_lock.get("probability_threshold") != config.probability_threshold
        or not method_lock.get("selected_by")
        or not method_lock.get("locked_at")
    ):
        raise PRLError(
            "method lock does not bind the selected development method and configuration"
        )
    if (
        not isinstance(evaluation_lock, dict)
        or evaluation_lock.get("schema") != "prl-faria-final-eval-lock/v1"
        or evaluation_lock.get("authorized") is not True
        or evaluation_lock.get("dataset") != "Dataset501_PRL"
        or evaluation_lock.get("aggregation") != "mean_logits_before_sigmoid"
        or evaluation_lock.get("protocol_lock_sha256") != protocol_lock_sha256
        or evaluation_lock.get("split_fingerprint") != split_fingerprint
        or evaluation_lock.get("method_lock_sha256") != method_lock_sha256
        or evaluation_lock.get("config_sha256") != config_sha256
        or evaluation_lock.get("fold_checkpoint_sha256") != checkpoint_sha256
        or not evaluation_lock.get("approved_by")
        or not evaluation_lock.get("approved_at")
    ):
        raise PRLError(
            "final-evaluation lock does not bind the approved method, config, and five checkpoints"
        )


def command_manifest_check(args: argparse.Namespace) -> dict[str, Any]:
    manifest = load_manifest(args.manifest, profile=args.profile)
    return redact_manifest_summary(manifest)


def command_generate_synthetic(args: argparse.Namespace) -> dict[str, str]:
    output = _private_path(args.output_root)
    return generate_synthetic_fixtures(output)


def command_validate_synthetic_splits(args: argparse.Namespace) -> dict[str, Any]:
    folds = validate_synthetic_splits(args.split_file)
    return {
        "profile": "synthetic",
        "fold_count": len(folds),
        "development_subjects": len(set().union(*(fold["train"] | fold["val"] for fold in folds))),
        "validation_subjects_per_fold": [len(fold["val"]) for fold in folds],
        "heldout_used": False,
    }


def command_preprocess(args: argparse.Namespace) -> dict[str, Any]:
    profile = args.profile
    spacing = args.spacing or ("synthetic" if profile == "synthetic" else "A")
    if profile == "synthetic":
        if args.case_id is not None:
            raise PRLError("--case-id is only available for an explicitly selected research fold")
        manifest = load_manifest(args.manifest, profile="synthetic")
        config = load_config("synthetic", "random", profile="synthetic")
        cases = list(manifest.cases.values())
        fingerprint = f"synthetic-fixture:{manifest.digest}"
        readonly = False
    elif profile == "research":
        if any(
            getattr(args, name, None) is None
            for name in ("raw_splits", "preprocessed_splits", "membership", "protocol_lock")
        ):
            raise SplitError(
                "research preprocessing requires both split files, membership, and protocol lock"
            )
        manifest, folds, fingerprint = _research_context(args)
        config = _research_config(spacing)
        if not 0 <= args.fold < 5:
            raise SplitError("fold must be in 0..4")
        train_cases, validation_cases = select_fold_cases(manifest, folds[args.fold])
        cases = train_cases + [case for case in validation_cases if case not in train_cases]
        if args.case_id is not None:
            cases = [case for case in cases if case.case_id == args.case_id]
            if not cases:
                raise SplitError("--case-id must name a case in the selected development fold")
        readonly = True
    else:
        raise PRLError("profile must be synthetic or research")
    output = _private_path(args.output_root)
    _private_parent(output)
    paths = preprocess_cases(
        manifest,
        cases,
        config=config,
        output_root=output,
        split_fingerprint=fingerprint,
        minimum_free_gib=config.minimum_free_gib if readonly else 0,
        require_readonly_input=readonly,
    )
    return {
        "profile": profile,
        "spacing": config.name,
        "prepared_case_count": len(paths),
        "prepared_root": str(output),
        "split_fingerprint": fingerprint,
        "heldout_preprocessed": False,
    }


def command_train(args: argparse.Namespace) -> dict[str, Any]:
    manifest, folds, fingerprint = _research_context(args)
    if not 0 <= args.fold < 5:
        raise SplitError("fold must be in 0..4")
    train_cases, validation_cases = select_fold_cases(manifest, folds[args.fold])
    config = _research_config(args.spacing, args.initialization)
    if args.initialization == "pretrained" and args.encoder_checkpoint is None:
        raise PRLError(
            "pretrained mode requires --encoder-checkpoint pointing to an authorized local file"
        )
    run_dir = _private_path(args.run_dir)
    _private_parent(run_dir)
    return train_fold(
        manifest,
        train_cases,
        validation_cases,
        config=config,
        prepared_root=args.prepared_root,
        output_root=run_dir,
        split_fingerprint=fingerprint,
        fold_number=args.fold,
        seed=args.seed,
        encoder_checkpoint=args.encoder_checkpoint,
        resume_checkpoint=args.resume,
    )


def command_validate(args: argparse.Namespace) -> dict[str, Any]:
    manifest, folds, fingerprint = _research_context(args)
    if not 0 <= args.fold < 5:
        raise SplitError("fold must be in 0..4")
    _, validation_cases = select_fold_cases(manifest, folds[args.fold])
    config = _research_config(args.spacing)
    model = build_research_model().cpu()
    payload = load_full_model(model, args.checkpoint)
    metadata = payload.get("metadata", {})
    if (
        payload.get("schema") != "prl-faria-checkpoint/v1"
        or metadata.get("fold_number") != args.fold
        or metadata.get("manifest_sha256") != manifest.digest
        or metadata.get("split_fingerprint") != fingerprint
        or metadata.get("config", {}).get("name") != config.name
    ):
        raise PRLError(
            "validation checkpoint does not match this manifest, fold, split, and spacing"
        )
    score, cases = _evaluate_cases(
        model,
        validation_cases,
        args.prepared_root,
        config=config,
        manifest_sha256=manifest.digest,
        split_fingerprint=fingerprint,
    )
    return {
        "fold": args.fold,
        "mean_native_dice": score,
        "validation_case_count": len(cases),
        "case_metrics_without_identifiers": [row["regions"] for row in cases],
        "heldout_used": False,
    }


def command_predict(args: argparse.Namespace) -> dict[str, Any]:
    manifest, folds, fingerprint = _research_context(args)
    all_development = set().union(*(fold["train"] | fold["val"] for fold in folds))
    case = manifest.cases.get(args.case_id)
    if case is None or case.subject_key not in all_development:
        raise SplitError("research predict accepts only an explicitly named development case")
    if case.label is not None:
        raise PRLError(
            "predict requires an unlabeled development case; labels are never read by this command"
        )
    output = _private_path(args.output_root)
    _private_parent(output)
    _read_only_roots(manifest, output)
    config = _research_config(args.spacing)
    model = build_research_model().cpu()
    payload = load_full_model(model, args.checkpoint)
    metadata = payload.get("metadata", {})
    if (
        payload.get("schema") != "prl-faria-checkpoint/v1"
        or metadata.get("manifest_sha256") != manifest.digest
        or metadata.get("split_fingerprint") != fingerprint
        or metadata.get("config", {}).get("name") != config.name
    ):
        raise PRLError("prediction checkpoint does not match this manifest, split, and spacing")
    exam = prepare_manifest_case(
        case,
        input_root=manifest.root,
        roots=manifest.roots,
        spacing_mm_ras=config.spacing_mm_ras,
    )
    path, inconsistent, _ = predict_exam(
        model,
        exam,
        output_root=output,
        relative_path=Path(case.case_id) / "prediction.nii.gz",
        patch_size=config.patch_size,
        overlap=config.sliding_overlap,
        threshold=config.probability_threshold,
    )
    return {
        "prediction_written": True,
        "output_root": "<private output root>",
        "core_outside_whole_voxels": inconsistent,
    }


def command_aggregate_oof(args: argparse.Namespace) -> dict[str, Any]:
    _, folds, fingerprint = _research_context(args)
    result = aggregate_oof_validation(args.run_directories, folds, split_fingerprint=fingerprint)
    if args.output:
        path = _private_path(args.output)
        _write_json(path, result)
    return result


def command_model_self_check(args: argparse.Namespace) -> dict[str, Any]:
    patch = tuple(args.patch_size)
    if len(patch) != 3 or any(size < 32 for size in patch) or any(size % 32 for size in patch):
        raise PRLError(
            "real-model self-check dimensions must be positive multiples of 32; default is 32×32×64"
        )
    torch.manual_seed(7301)
    torch.set_num_threads(2)
    model = build_research_model().cpu().eval()
    try:
        with torch.inference_mode():
            result = model(torch.zeros((1, 3, *patch), dtype=torch.float32))
        if (
            not isinstance(result, torch.Tensor)
            or result.shape != (1, 2, *patch)
            or not torch.isfinite(result).all()
        ):
            raise PRLError("pinned real model failed its finite [1,2,X,Y,Z] self-check")
        return {
            "architecture": "asparagus.resenc_unet_b",
            "weights": "random initialization; no pretrained weights loaded",
            "input_shape": [1, 3, *patch],
            "output_shape": list(result.shape),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "finite": True,
        }
    finally:
        del model


def command_checkpoint_audit(args: argparse.Namespace) -> dict[str, Any]:
    model = build_research_model().cpu()
    report = audit_encoder_checkpoint(model, args.checkpoint)
    return {
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "architecture": "asparagus.resenc_unet_b",
        **report,
    }


class _TinyDemoModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(3, 8, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv3d(8, 2, kernel_size=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


def _demo_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path) for path in sorted(root.rglob("*.nii.gz"))
    }


def _center_patch(values: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    before = [
        max(0, target - source) // 2
        for target, source in zip(shape, values.shape[-3:], strict=True)
    ]
    after = [
        max(0, target - source - left)
        for target, source, left in zip(shape, values.shape[-3:], before, strict=True)
    ]
    values = F.pad(values, (before[2], after[2], before[1], after[1], before[0], after[0]))
    slices = tuple(
        slice(max(0, (size - target) // 2), max(0, (size - target) // 2) + target)
        for size, target in zip(values.shape[-3:], shape, strict=True)
    )
    return values[(..., *slices)]


def command_demo(args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cpu":
        raise PRLError("the synthetic demo currently supports CPU only")
    output = _private_path(args.output_root)
    if output.exists() and any(output.iterdir()):
        raise PRLError(f"demo output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    generated = generate_synthetic_fixtures(output / "synthetic")
    original_hashes = _demo_hashes(output / "synthetic")
    manifest = load_manifest(generated["manifest"], profile="synthetic")
    config = load_config("synthetic", "random", profile="synthetic")
    prepared_root = output / "prepared"
    preprocess_cases(
        manifest,
        manifest.cases.values(),
        config=config,
        output_root=prepared_root,
        split_fingerprint=f"synthetic-fixture:{manifest.digest}",
        minimum_free_gib=0,
        require_readonly_input=False,
    )
    labeled = next(case for case in manifest.cases.values() if case.label is not None)
    exam, _ = load_prepared_exam(prepared_root / labeled.case_id)
    images = torch.from_numpy(np.array(exam.images, dtype=np.float32, copy=True))[None]
    labels = torch.from_numpy(np.array(exam.label, dtype=np.float32, copy=True))[None, None]
    patch = config.patch_size
    image_patch = _center_patch(images, patch)
    label_patch = _center_patch(labels, patch)
    target = regions_from_labels(label_patch)
    torch.manual_seed(419)
    torch.set_num_threads(1)
    model = _TinyDemoModel().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=False)
    optimizer.zero_grad(set_to_none=True)
    loss = bce_soft_dice_loss(model(image_patch), target)
    if not torch.isfinite(loss):
        raise PRLError("synthetic demo loss is non-finite")
    loss.backward()
    optimizer.step()
    checkpoint = output / "checkpoints" / "synthetic-tiny-demo.ckpt"
    atomic_torch_save(
        {"schema": "synthetic-demo/v1", "model_state": model.state_dict()}, checkpoint
    )
    reloaded = _TinyDemoModel().cpu()
    load_full_model(reloaded, checkpoint)
    reloaded.eval()
    prediction_root = output / "predictions"
    prediction_root.mkdir(exist_ok=True)
    evaluated = None
    outputs = []
    for case in manifest.cases.values():
        prepared_exam, _ = load_prepared_exam(prepared_root / case.case_id)
        path, inconsistent, prediction = predict_exam(
            reloaded,
            prepared_exam,
            output_root=prediction_root,
            relative_path=Path(case.case_id) / "prediction.nii.gz",
            patch_size=patch,
            overlap=0.5,
            threshold=0.5,
        )
        row = {
            "case_id": case.case_id,
            "prediction": str(path),
            "core_outside_whole_voxels": inconsistent,
        }
        if case.label is not None:
            row["metrics"] = label_metrics(
                prediction, prepared_exam.label_native_on_qsm, prepared_exam.native_affine_mm
            )
            evaluated = row
        outputs.append(row)
    after_hashes = _demo_hashes(output / "synthetic")
    if original_hashes != after_hashes:
        raise PRLError(
            "synthetic input hashes changed during preprocessing, training, or inference"
        )
    result = {
        "schema": "prl-faria-synthetic-demo/v1",
        "synthetic_only": True,
        "clinical_claims": False,
        "model": "local tiny demonstration model; not the research architecture",
        "optimizer_updates": 1,
        "loss": float(loss.detach()),
        "checkpoint_reloaded": True,
        "input_hashes_unchanged": True,
        "input_file_count": len(original_hashes),
        "prediction_count_including_unlabeled_case": len(outputs),
        "evaluated_labeled_case": evaluated,
        "predictions": outputs,
        "output_root": str(output),
    }
    _write_json(output / "demo_summary.json", result)
    return result


def command_cpu_smoke(_: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(13)
    model = _TinyDemoModel().cpu()
    image = torch.randn((1, 3, 12, 10, 9))
    labels = torch.randint(0, 3, (1, 1, 12, 10, 9))
    loss = bce_soft_dice_loss(model(image), regions_from_labels(labels))
    loss.backward()
    if not torch.isfinite(loss) or any(
        parameter.grad is None or not torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    ):
        raise PRLError("tiny CPU smoke pass produced invalid loss or gradients")
    return {
        "device": "cpu",
        "model": "tiny synthetic only",
        "loss": float(loss.detach()),
        "finite_gradients": True,
    }


def command_final_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not args.authorize_heldout_evaluation:
        raise PRLError(
            "held-out evaluation is closed; explicit authorization and a reviewed lock are required"
        )
    try:
        evaluation_lock = json.loads(Path(args.evaluation_lock).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PRLError("cannot read final-evaluation authorization lock") from exc
    if not isinstance(evaluation_lock, dict):
        raise PRLError("final-evaluation lock must contain a JSON object")
    method_path = Path(args.method_lock)
    if method_path.is_symlink():
        raise PRLError("method lock must be a regular file, not a symbolic link")
    try:
        method_lock = json.loads(method_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PRLError("cannot read development method lock") from exc
    manifest, folds, fingerprint = _research_context(args)
    protocol_hash = sha256_file(args.protocol_lock)
    expected_checkpoint_hashes = evaluation_lock.get("fold_checkpoint_sha256")
    if not isinstance(expected_checkpoint_hashes, dict) or set(expected_checkpoint_hashes) != {
        str(i) for i in range(5)
    }:
        raise PRLError("final-evaluation lock must bind all five fold checkpoints by SHA-256")
    checkpoint_hashes = {
        str(fold_number): sha256_file(checkpoint)
        for fold_number, checkpoint in enumerate(args.fold_checkpoints)
    }
    config = _research_config(args.spacing, args.initialization)
    _validate_final_eval_locks(
        evaluation_lock,
        method_lock,
        protocol_lock_sha256=protocol_hash,
        split_fingerprint=fingerprint,
        checkpoint_sha256=checkpoint_hashes,
        method_lock_sha256=sha256_file(method_path),
        config=config,
    )
    membership = json.loads(Path(args.membership).read_text())
    heldout_subjects = set(membership["test"])
    cases_by_subject: dict[str, list[Any]] = {}
    for case in manifest.cases.values():
        if case.subject_key in heldout_subjects:
            cases_by_subject.setdefault(case.subject_key, []).append(case)
    if set(cases_by_subject) != heldout_subjects or any(
        len(cases) != 1 for cases in cases_by_subject.values()
    ):
        raise SplitError("final evaluation requires exactly one manifest case per held-out subject")
    test_cases = [cases_by_subject[subject][0] for subject in sorted(heldout_subjects)]
    if any(case.label is None for case in test_cases):
        raise PRLError(
            "final-evaluation references must be explicitly named in the reviewed manifest"
        )
    output = _private_path(args.output_root)
    _private_parent(output)
    if output.exists() and any(output.iterdir()):
        raise PRLError("final-evaluation output directory must be empty")
    _read_only_roots(manifest, output)
    model_metadata = []
    for fold_number, checkpoint in enumerate(args.fold_checkpoints):
        model = build_research_model().cpu()
        payload = load_full_model(model, checkpoint)
        metadata = payload.get("metadata", {})
        if (
            payload.get("schema") != "prl-faria-checkpoint/v1"
            or metadata.get("fold_number") != fold_number
            or metadata.get("manifest_sha256") != manifest.digest
            or metadata.get("split_fingerprint") != fingerprint
            or metadata.get("config") != asdict(config)
        ):
            raise PRLError(
                f"fold {fold_number} checkpoint is incompatible with the locked final evaluation"
            )
        model_metadata.append(metadata)
        del model
    if any(metadata["config"] != model_metadata[0]["config"] for metadata in model_metadata[1:]):
        raise PRLError("five fold checkpoints do not share an identical model configuration")

    results = []
    for case in test_cases:
        image_only_case = replace(case, label=None, label_root=None, label_provenance=None)
        exam = prepare_manifest_case(
            image_only_case,
            input_root=manifest.root,
            roots=manifest.roots,
            spacing_mm_ras=config.spacing_mm_ras,
        )
        accumulated = None
        for checkpoint in args.fold_checkpoints:
            model = build_research_model().cpu().eval()
            load_full_model(model, checkpoint)
            logits = sliding_window_logits(
                model,
                exam.images,
                patch_size=config.patch_size,
                overlap=config.sliding_overlap,
                device="cpu",
            )
            accumulated = logits if accumulated is None else accumulated + logits
            del model
        mean_logits = accumulated / len(args.fold_checkpoints)
        probabilities = restore_native_probabilities(exam, mean_logits)
        prediction, inconsistent = decode_regions(
            probabilities, threshold=config.probability_threshold
        )
        saved = write_prediction(
            prediction,
            affine_mm=exam.native_affine_mm,
            output_root=output,
            relative_path=Path(case.case_id) / "prediction.nii.gz",
        )
        label_root = manifest.roots.get(case.label_root or "")
        if label_root is None:
            raise PRLError(f"held-out case {case.case_id} has an unconfigured label root")
        reference = load_nifti(secure_path(manifest.root, case.images["qsm"]))
        label = load_nifti(secure_path(label_root, case.label), categorical=True)
        assert_same_physical_coverage(reference, label)
        aligned = resample_from_to(
            nib.Nifti1Image(label.data, label.affine_mm),
            (exam.native_shape, exam.native_affine_mm),
            order=0,
            mode="constant",
            cval=0,
        )
        target = np.rint(np.asarray(aligned.dataobj)).astype(np.uint8)
        if set(np.unique(target).tolist()) - {0, 1, 2}:
            raise PRLError(
                f"held-out reference for {case.case_id} has invalid labels after alignment"
            )
        results.append(
            {
                "case_id": case.case_id,
                "subject_key": case.subject_key,
                "prediction": str(saved),
                "core_outside_whole_voxels": inconsistent,
                "regions": label_metrics(prediction, target, exam.native_affine_mm),
            }
        )
    result = {
        "schema": "prl-faria-final-evaluation/v1",
        "protocol_lock_sha256": evaluation_lock["protocol_lock_sha256"],
        "split_fingerprint": fingerprint,
        "aggregation": "mean_logits_before_sigmoid",
        "heldout_subject_count": len(results),
        "subjects": results,
    }
    _write_json(output / "final_evaluation.json", result)
    return {
        "schema": result["schema"],
        "protocol_lock_sha256": result["protocol_lock_sha256"],
        "split_fingerprint": fingerprint,
        "aggregation": result["aggregation"],
        "heldout_subject_count": len(results),
        "result_file": "<private output root>/final_evaluation.json",
    }


def _add_split_arguments(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument("--raw-splits", required=required)
    parser.add_argument("--preprocessed-splits", required=required)
    parser.add_argument("--membership", required=required)
    parser.add_argument("--protocol-lock", required=required)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prl-faria", description="Local split-safe PRL research implementation"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    item = subparsers.add_parser(
        "manifest-check", help="validate a manifest without opening NIfTI files"
    )
    item.add_argument("--manifest", required=True)
    item.add_argument("--profile", choices=("synthetic", "research"), required=True)
    item.set_defaults(handler=command_manifest_check)

    item = subparsers.add_parser(
        "generate-synthetic", help="create deterministic fictional NIfTI fixtures"
    )
    item.add_argument("--output-root", default=".local/synthetic")
    item.set_defaults(handler=command_generate_synthetic)

    item = subparsers.add_parser(
        "synthetic-splits-check", help="validate metadata-only synthetic 31/9 fold fixtures"
    )
    item.add_argument("--split-file", required=True)
    item.set_defaults(handler=command_validate_synthetic_splits)

    item = subparsers.add_parser(
        "preprocess", help="materialize selected synthetic or development cases"
    )
    item.add_argument("--manifest", required=True)
    item.add_argument("--profile", choices=("synthetic", "research"), required=True)
    item.add_argument("--spacing", choices=("A", "B"))
    item.add_argument("--fold", type=int, default=0)
    item.add_argument("--case-id", help="optionally preprocess only this selected development case")
    item.add_argument("--output-root", required=True)
    _add_split_arguments(item, required=False)
    item.set_defaults(handler=command_preprocess)

    item = subparsers.add_parser(
        "train", help="train one selected development fold; --resume continues that run"
    )
    item.add_argument("--manifest", required=True)
    item.add_argument("--spacing", choices=("A", "B"), default="A")
    item.add_argument("--fold", type=int, choices=range(5), required=True)
    item.add_argument("--prepared-root", required=True)
    item.add_argument("--run-dir", required=True)
    item.add_argument("--initialization", choices=("pretrained", "random"), default="pretrained")
    item.add_argument("--encoder-checkpoint")
    item.add_argument("--resume")
    item.add_argument("--seed", type=int, default=42)
    _add_split_arguments(item)
    item.set_defaults(handler=command_train)

    item = subparsers.add_parser(
        "validate", help="score one checkpoint on only its development validation fold"
    )
    item.add_argument("--manifest", required=True)
    item.add_argument("--spacing", choices=("A", "B"), default="A")
    item.add_argument("--fold", type=int, choices=range(5), required=True)
    item.add_argument("--prepared-root", required=True)
    item.add_argument("--checkpoint", required=True)
    _add_split_arguments(item)
    item.set_defaults(handler=command_validate)

    item = subparsers.add_parser(
        "predict", help="predict one explicitly named unlabeled development case"
    )
    item.add_argument("--manifest", required=True)
    item.add_argument("--spacing", choices=("A", "B"), default="A")
    item.add_argument("--case-id", required=True)
    item.add_argument("--checkpoint", required=True)
    item.add_argument("--output-root", required=True)
    _add_split_arguments(item)
    item.set_defaults(handler=command_predict)

    item = subparsers.add_parser(
        "aggregate-oof", help="aggregate the five saved development validation results"
    )
    item.add_argument("--manifest", required=True)
    item.add_argument("--run-directories", nargs=5, required=True)
    item.add_argument("--output")
    _add_split_arguments(item)
    item.set_defaults(handler=command_aggregate_oof)

    item = subparsers.add_parser(
        "cpu-smoke", help="run a small synthetic-only CPU forward/backward check"
    )
    item.set_defaults(handler=command_cpu_smoke)

    item = subparsers.add_parser(
        "demo", help="train, save, reload, predict and evaluate a tiny synthetic model"
    )
    item.add_argument("--output-root", default=".local/demo")
    item.add_argument("--device", choices=("cpu",), default="cpu")
    item.set_defaults(handler=command_demo)

    item = subparsers.add_parser(
        "model-self-check", help="run the actual pinned untrained resenc_unet_b"
    )
    item.add_argument("--patch-size", nargs=3, type=int, default=(32, 32, 64))
    item.set_defaults(handler=command_model_self_check)

    item = subparsers.add_parser(
        "checkpoint-audit", help="audit a local encoder file against the real architecture"
    )
    item.add_argument("--checkpoint", required=True)
    item.set_defaults(handler=command_checkpoint_audit)

    item = subparsers.add_parser(
        "final-evaluate", help="explicitly gated five-fold held-out evaluation"
    )
    item.add_argument("--manifest", required=True)
    item.add_argument("--spacing", choices=("A", "B"), default="A")
    item.add_argument("--fold-checkpoints", nargs=5, required=True)
    item.add_argument("--initialization", choices=("pretrained", "random"), default="pretrained")
    item.add_argument("--method-lock", required=True)
    item.add_argument("--evaluation-lock", required=True)
    item.add_argument("--authorize-heldout-evaluation", action="store_true")
    item.add_argument("--output-root", required=True)
    _add_split_arguments(item)
    item.set_defaults(handler=command_final_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except (PRLError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
