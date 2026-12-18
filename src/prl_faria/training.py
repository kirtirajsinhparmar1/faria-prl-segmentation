from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW

from .checkpoint import (
    audit_encoder_checkpoint,
    restore_training_checkpoint,
    save_training_checkpoint,
)
from .config import RunConfig
from .errors import PRLError
from .inference import restore_native_probabilities, sliding_window_logits
from .losses import bce_soft_dice_loss
from .manifest import Case, Manifest
from .metrics import label_metrics
from .model import build_research_model
from .preprocess import load_prepared_exam, sha256_file
from .safety import ensure_free_space, safe_destination, validate_io_roots
from .targets import decode_regions, regions_from_labels


def _run_provenance() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    sources = [root / "src" / "prl_faria", root / "configs"]
    sources.extend(
        root / name
        for name in ("pyproject.toml", "requirements-dev.txt", "requirements-research.txt")
    )
    paths = sorted(
        path
        for source in sources
        for path in ([source] if source.is_file() else source.rglob("*"))
        if path.is_file() and not path.is_symlink()
    )
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    packages = (
        "prl-faria",
        "numpy",
        "scipy",
        "nibabel",
        "torch",
        "torchvision",
        "lightning",
        "asparagus",
        "asparagus_preprocessing",
        "gardening_tools",
    )
    dependencies = {}
    for package in packages:
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    return {
        "code_sha256": digest.hexdigest(),
        "dependencies": dependencies,
        "transforms": {
            "cpu": "asparagus.CPU_seg_train_transforms(normalize=False)",
            "gpu": "asparagus.GPU_all_train_transforms(ndim=3, deep_supervision=False)",
            "schedule": "asparagus.sawtooth_warmup_cosine_decay_schedule",
            "asparagus_commit": "a074e1fb656ca7c4786b23122ccffb8dab4f6662",
            "gardening_tools_commit": "4b669887416f831e6668bfb1ba9cdfa11acee648",
        },
    }


def _training_transforms(patch_size: tuple[int, int, int]):
    try:
        from asparagus.functional.lr_scheduling import sawtooth_warmup_cosine_decay_schedule
        from asparagus.modules.transforms.presets.train import (
            CPU_seg_train_transforms,
            GPU_all_train_transforms,
        )
    except ImportError as exc:
        raise PRLError(
            "research training needs the pinned Asparagus, gardening_tools, and torchvision "
            "packages from requirements-research.txt"
        ) from exc
    return (
        CPU_seg_train_transforms(patch_size=patch_size, normalize=False),
        GPU_all_train_transforms(ndim=3, deep_supervision=False),
        sawtooth_warmup_cosine_decay_schedule,
    )


def _optimizer_and_scheduler(model: torch.nn.Module, config: RunConfig, schedule):
    encoder = [
        parameter for name, parameter in model.named_parameters() if name.startswith("encoder.")
    ]
    decoder = [
        parameter for name, parameter in model.named_parameters() if name.startswith("decoder.")
    ]
    classified = len(encoder) + len(decoder)
    if not encoder or not decoder or classified != sum(1 for _ in model.parameters()):
        raise PRLError(
            "research architecture parameters must divide exactly into encoder and decoder"
        )
    groups = [{"params": encoder, "name": "encoder"}, {"params": decoder, "name": "decoder"}]
    optimizer = AdamW(
        groups,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        amsgrad=False,
        betas=config.adam_betas,
        fused=False,
    )
    scheduler = schedule(
        optimizer,
        config.decoder_warmup_epochs,
        config.encoder_warmup_epochs,
        config.train_steps_per_epoch,
        config.cosine_period_ratio,
        config.epochs,
    )
    return optimizer, scheduler


def _load_training_batch(
    case_dir: Path, *, patch_size: tuple[int, int, int], cpu_transform, gpu_transform
):
    try:
        images = np.load(case_dir / "images.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(case_dir / "label.npy", mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise PRLError(
            f"training case is not preprocessed or has no label: {case_dir.name}"
        ) from exc
    if labels.ndim != 3 or images.shape != (3, *labels.shape):
        raise PRLError(f"training arrays have inconsistent shapes: {case_dir.name}")
    image_tensor = torch.from_numpy(np.array(images, dtype=np.float32, copy=True))
    label_tensor = torch.from_numpy(np.array(labels, dtype=np.float32, copy=True))[None]
    batch = {"image": image_tensor, "label": label_tensor, "file_path": [case_dir.name]}
    batch = cpu_transform(batch)
    batch["image"] = batch["image"][None]
    batch["label"] = batch["label"][None]
    batch = gpu_transform(batch)
    if batch["image"].shape[1:] != (3, *patch_size):
        raise PRLError("pinned training transforms did not return the configured patch shape")
    return batch["image"], batch["label"]


def _evaluate_cases(
    model: torch.nn.Module,
    cases: list[Case],
    prepared_root: Path,
    *,
    config: RunConfig,
    manifest_sha256: str,
    split_fingerprint: str,
) -> tuple[float, list[dict[str, Any]]]:
    values = []
    per_case = []
    model.eval()
    with torch.inference_mode():
        for case in cases:
            exam, metadata = load_prepared_exam(prepared_root / case.case_id)
            if (
                metadata.get("case_id") != case.case_id
                or metadata.get("spacing_profile") != config.name
                or metadata.get("manifest_sha256") != manifest_sha256
                or metadata.get("split_fingerprint") != split_fingerprint
            ):
                raise PRLError(f"prepared validation metadata mismatch for {case.case_id}")
            if exam.label_native_on_qsm is None:
                raise PRLError(f"validation case {case.case_id} has no approved reference label")
            logits = sliding_window_logits(
                model,
                exam.images,
                patch_size=config.patch_size,
                overlap=config.sliding_overlap,
                device="cpu",
            )
            probabilities = restore_native_probabilities(exam, logits)
            prediction, _ = decode_regions(probabilities, threshold=config.probability_threshold)
            metrics = label_metrics(prediction, exam.label_native_on_qsm, exam.native_affine_mm)
            dice_values = [metrics[key]["dice"] for key in ("whole", "core")]
            values.extend(float(value) for value in dice_values if value is not None)
            per_case.append(
                {
                    "case_id": case.case_id,
                    "subject_key": case.subject_key,
                    "regions": metrics,
                }
            )
    if not values:
        raise PRLError("validation has no defined whole/core Dice values")
    return float(np.mean(values)), per_case


def train_fold(
    manifest: Manifest,
    train_cases: list[Case],
    validation_cases: list[Case],
    *,
    config: RunConfig,
    prepared_root: str | Path,
    output_root: str | Path,
    split_fingerprint: str,
    fold_number: int,
    seed: int,
    encoder_checkpoint: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    if config.profile != "research":
        raise PRLError(
            "research training requires spacing A or B config, not the synthetic profile"
        )
    if config.device != "cpu":
        raise PRLError("the deterministic reference trainer currently supports CPU float32 only")
    if not train_cases or not validation_cases:
        raise PRLError("training requires non-empty development train and validation cases")
    if any(case.label is None for case in train_cases + validation_cases):
        raise PRLError("training and validation cases require explicitly selected labels")
    prepared = Path(prepared_root).resolve(strict=True)
    out = Path(output_root)
    validate_io_roots(prepared, out, require_readonly_input=False)
    for case in train_cases + validation_cases:
        if (prepared / case.case_id).is_symlink():
            raise PRLError(f"prepared case must not be a symbolic link: {case.case_id}")
        try:
            metadata = json.loads((prepared / case.case_id / "metadata.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise PRLError(f"prepared case metadata is missing or invalid: {case.case_id}") from exc
        if (
            metadata.get("schema") != "prl-faria-prepared/v1"
            or metadata.get("case_id") != case.case_id
            or metadata.get("subject_key") != case.subject_key
            or metadata.get("manifest_sha256") != manifest.digest
            or metadata.get("split_fingerprint") != split_fingerprint
            or metadata.get("spacing_profile") != config.name
            or metadata.get("spacing_mm_ras") != list(config.spacing_mm_ras)
        ):
            raise PRLError(f"prepared case provenance differs from selected fold: {case.case_id}")
    if len({case.subject_key for case in validation_cases}) != len(validation_cases):
        raise PRLError("validation must contain exactly one selected case per subject")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    model = build_research_model().cpu()
    transfer_report = None
    if config.initialization == "pretrained":
        if encoder_checkpoint is None:
            raise PRLError("pretrained mode requires an explicit local encoder checkpoint")
        transfer_report = audit_encoder_checkpoint(model, encoder_checkpoint)
    elif encoder_checkpoint is not None:
        raise PRLError("random control mode must not load an encoder checkpoint")
    cpu_transform, gpu_transform, schedule = _training_transforms(config.patch_size)
    optimizer, scheduler = _optimizer_and_scheduler(model, config, schedule)
    run_metadata = {
        "config": asdict(config),
        "provenance": _run_provenance(),
        "manifest_sha256": manifest.digest,
        "split_fingerprint": split_fingerprint,
        "fold_number": fold_number,
        "seed": seed,
        "initialization": config.initialization,
        "encoder_checkpoint_sha256": sha256_file(encoder_checkpoint)
        if encoder_checkpoint
        else None,
        "train_case_count": len(train_cases),
        "validation_case_count": len(validation_cases),
    }
    run_dir = out
    if run_dir.exists() and any(run_dir.iterdir()) and resume_checkpoint is None:
        raise PRLError("refusing to start a new run in a non-empty output directory")
    if (
        resume_checkpoint is not None
        and Path(resume_checkpoint).resolve().parent != run_dir.resolve()
    ):
        raise PRLError("resume checkpoint must be inside the selected run directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    expected_checkpoint_bytes = (
        sum(parameter.numel() * 12 for parameter in model.parameters()) + 64 * 1024**2
    )
    ensure_free_space(run_dir, config.minimum_free_gib, expected_checkpoint_bytes)
    start_epoch = 0
    global_step = 0
    best_score = float("-inf")
    if resume_checkpoint is not None:
        start_epoch, global_step, best_score = restore_training_checkpoint(
            resume_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            expected_metadata=run_metadata,
        )
        if start_epoch >= config.epochs:
            raise PRLError("resume checkpoint has already completed all configured epochs")
    history_path = run_dir / "history.jsonl"
    for epoch in range(start_epoch, config.epochs):
        started = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(config.train_steps_per_epoch):
            for _microbatch in range(config.gradient_accumulation):
                case = random.choice(train_cases)
                image, label = _load_training_batch(
                    Path(prepared_root) / case.case_id,
                    patch_size=config.patch_size,
                    cpu_transform=cpu_transform,
                    gpu_transform=gpu_transform,
                )
                target = regions_from_labels(label)
                logits = model(image)
                loss = bce_soft_dice_loss(logits, target) / config.gradient_accumulation
                if not torch.isfinite(loss):
                    raise PRLError("training loss became non-finite")
                loss.backward()
                losses.append(float(loss.detach()) * config.gradient_accumulation)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1
        completed_epoch = epoch + 1
        record: dict[str, Any] = {
            "epoch": completed_epoch,
            "global_step": global_step,
            "train_loss": float(np.mean(losses)),
            "encoder_lr": optimizer.param_groups[0]["lr"],
            "decoder_lr": optimizer.param_groups[1]["lr"],
            "elapsed_seconds": time.monotonic() - started,
        }
        should_validate = (
            completed_epoch % config.validation_interval_epochs == 0
            or completed_epoch == config.epochs
        )
        if should_validate:
            score, val_rows = _evaluate_cases(
                model,
                validation_cases,
                prepared,
                config=config,
                manifest_sha256=manifest.digest,
                split_fingerprint=split_fingerprint,
            )
            record["validation_mean_native_dice"] = score
            record["validation_cases"] = val_rows
            validation_record = {
                "schema": "prl-faria-validation/v1",
                "epoch": completed_epoch,
                "fold_number": fold_number,
                "manifest_sha256": manifest.digest,
                "split_fingerprint": split_fingerprint,
                "mean_native_dice": score,
                "cases": val_rows,
            }
            temp_validation = run_dir / ".validation.json.tmp"
            temp_validation.write_text(
                json.dumps(validation_record, indent=2, sort_keys=True) + "\n"
            )
            os.replace(temp_validation, run_dir / "last_validation.json")
            if score > best_score:
                best_score = score
                save_training_checkpoint(
                    run_dir / "best.ckpt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=completed_epoch,
                    global_step=global_step,
                    best_score=best_score,
                    metadata=run_metadata,
                )
                temp_best = run_dir / ".best_validation.json.tmp"
                temp_best.write_text(json.dumps(validation_record, indent=2, sort_keys=True) + "\n")
                os.replace(temp_best, run_dir / "best_validation.json")
        with history_path.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        save_training_checkpoint(
            run_dir / "latest.ckpt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=completed_epoch,
            global_step=global_step,
            best_score=best_score,
            metadata=run_metadata,
        )
    result = {
        "run_dir": str(run_dir),
        "best_checkpoint": str(run_dir / "best.ckpt"),
        "latest_checkpoint": str(run_dir / "latest.ckpt"),
        "best_validation_mean_native_dice": best_score,
        "global_step": global_step,
        "transfer_audit": transfer_report,
        "run_metadata": run_metadata,
    }
    record_path = safe_destination(run_dir, "run_record.json")
    record_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result
