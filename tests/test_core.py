from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from torch import nn

from prl_faria.checkpoint import (
    audit_encoder_checkpoint,
    load_full_model,
    restore_training_checkpoint,
    save_training_checkpoint,
)
from prl_faria.config import load_config
from prl_faria.errors import CheckpointError, GeometryError, PRLError, SplitError
from prl_faria.evaluation import aggregate_oof_validation
from prl_faria.geometry import compute_target_grid, load_nifti, prepare_manifest_case
from prl_faria.inference import sliding_window_logits, write_prediction
from prl_faria.losses import bce_soft_dice_loss
from prl_faria.manifest import (
    load_manifest,
    validate_research_splits,
    validate_synthetic_splits,
)
from prl_faria.metrics import binary_metrics
from prl_faria.normalization import normalize_channels
from prl_faria.preprocess import load_prepared_exam, preprocess_cases, sha256_file
from prl_faria.synthetic import _synthetic_splits, generate_synthetic_fixtures
from prl_faria.targets import decode_regions, regions_from_labels
from prl_faria.training import _load_training_batch


class _ConstantLogitModel(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.ones((values.shape[0], 2, *values.shape[-3:]), device=values.device)


class _TinyCheckpointModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.stem = nn.Module()
        self.encoder.stem.conv1 = nn.Module()
        self.encoder.stem.conv1.conv = nn.Conv3d(3, 2, 3, padding=1)
        self.encoder.body = nn.Conv3d(2, 2, 1)
        self.decoder = nn.Conv3d(2, 2, 1)


def _source_and_manifest(tmp_path: Path):
    generated = generate_synthetic_fixtures(tmp_path / "source")
    manifest = load_manifest(generated["manifest"], profile="synthetic")
    return generated, manifest


def test_training_batch_adds_batch_dimension_between_source_transforms(tmp_path: Path) -> None:
    case_dir = tmp_path / "prepared-case"
    case_dir.mkdir()
    np.save(case_dir / "images.npy", np.zeros((3, 8, 9, 10), dtype=np.float32))
    np.save(case_dir / "label.npy", np.zeros((8, 9, 10), dtype=np.float32))

    def cpu_transform(batch):
        assert batch["image"].shape == (3, 8, 9, 10)
        assert batch["label"].shape == (1, 8, 9, 10)
        return batch

    def gpu_transform(batch):
        assert batch["image"].shape == (1, 3, 8, 9, 10)
        assert batch["label"].shape == (1, 1, 8, 9, 10)
        return batch

    image, label = _load_training_batch(
        case_dir,
        patch_size=(8, 9, 10),
        cpu_transform=cpu_transform,
        gpu_transform=gpu_transform,
    )
    assert image.shape == (1, 3, 8, 9, 10)
    assert label.shape == (1, 1, 8, 9, 10)


def test_manifest_rejects_wrapped_phase_and_non_object_root(tmp_path: Path) -> None:
    generated, _ = _source_and_manifest(tmp_path)
    manifest_path = Path(generated["manifest"])
    payload = json.loads(manifest_path.read_text())
    payload["cases"][0]["phase_representation"] = "wrapped"
    invalid_phase = tmp_path / "invalid-phase.json"
    invalid_phase.write_text(json.dumps(payload))
    with pytest.raises(PRLError, match="wrapped phase is rejected"):
        load_manifest(invalid_phase, profile="synthetic")

    payload["cases"][0]["phase_representation"] = []
    invalid_phase.write_text(json.dumps(payload))
    with pytest.raises(PRLError, match="wrapped phase is rejected"):
        load_manifest(invalid_phase, profile="synthetic")

    invalid_root = tmp_path / "invalid-root.json"
    invalid_root.write_text("[]")
    with pytest.raises(PRLError, match="root must be a JSON object"):
        load_manifest(invalid_root, profile="synthetic")


def test_config_profiles_and_synthetic_split_metadata(tmp_path: Path) -> None:
    config_a = load_config("A", "random")
    config_b = load_config("B", "pretrained")
    synthetic = load_config("synthetic", "random", profile="synthetic")
    assert config_a.patch_size == (160, 160, 160)
    assert config_a.optimizer == "AdamW" and config_a.adam_betas == (0.9, 0.98)
    assert config_b.spacing_mm_ras == (0.5, 0.5, 1.0)
    assert synthetic.profile == "synthetic" and synthetic.patch_size == (16, 16, 16)

    generated, _ = _source_and_manifest(tmp_path)
    folds = validate_synthetic_splits(generated["splits"])
    assert [len(fold["val"]) for fold in folds] == [7, 6, 6, 6, 6]
    assert len(set().union(*(fold["val"] for fold in folds))) == 31


def test_target_grid_preserves_voxel_edge_coverage() -> None:
    theta = np.deg2rad(9)
    affine = np.eye(4)
    affine[:3, :3] = [
        [0.8 * np.cos(theta), -np.sin(theta), 0],
        [0.8 * np.sin(theta), np.cos(theta), 0],
        [0, 0, 1.4],
    ]
    affine[:3, 3] = (13, -7, 4)
    shape = (33, 35, 31)
    spacing = np.array((0.5, 0.5, 1.0))
    out_shape, out_affine = compute_target_grid(shape, affine, tuple(spacing))
    direction = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    corners = (
        np.array(np.meshgrid(*[(-0.5, n - 0.5) for n in shape], indexing="ij")).reshape(3, -1).T
    )
    source_world = (affine[:3, :3] @ corners.T + affine[:3, 3:4]).T
    source_coordinates = np.linalg.solve(direction, source_world.T).T
    first = np.linalg.solve(direction, out_affine[:3, 3]) - spacing / 2
    last = first + np.asarray(out_shape) * spacing
    assert np.allclose(first, source_coordinates.min(axis=0), atol=1e-6)
    assert np.all(last >= source_coordinates.max(axis=0))
    assert np.all(last - source_coordinates.max(axis=0) < spacing + 1e-6)


def test_preprocess_synthetic_cases_normalizes_and_preserves_native_label(tmp_path: Path) -> None:
    generated, manifest = _source_and_manifest(tmp_path)
    source = Path(generated["root"])
    before = {str(path.relative_to(source)): sha256_file(path) for path in source.rglob("*.nii.gz")}
    config = load_config("synthetic", "random", profile="synthetic")
    prepared_root = tmp_path / "prepared"
    paths = preprocess_cases(
        manifest,
        manifest.cases.values(),
        config=config,
        output_root=prepared_root,
        split_fingerprint=f"synthetic-fixture:{manifest.digest}",
        minimum_free_gib=0,
        require_readonly_input=False,
    )
    assert len(paths) == 2
    labeled = next(case for case in manifest.cases.values() if case.label is not None)
    exam, metadata = load_prepared_exam(prepared_root / labeled.case_id)
    assert exam.images.shape == (3, *exam.working_shape)
    assert (
        exam.label_native_on_qsm is not None and exam.label_native_on_qsm.shape == exam.native_shape
    )
    assert set(np.unique(exam.label_native_on_qsm)) == {0, 1, 2}
    assert np.allclose(exam.images.mean(axis=(1, 2, 3)), 0, atol=1e-5)
    assert np.allclose(exam.images.std(axis=(1, 2, 3)), 1, atol=1e-5)
    assert metadata["channel_order"] == ["qsm", "phase", "flair"]
    assert before == {
        str(path.relative_to(source)): sha256_file(path) for path in source.rglob("*.nii.gz")
    }


def test_geometry_rejects_misaligned_and_fractional_labels(tmp_path: Path) -> None:
    generated, manifest = _source_and_manifest(tmp_path)
    case = next(iter(manifest.cases.values()))
    phase_path = Path(generated["root"]) / "images" / case.images["phase"]
    phase = nib.load(str(phase_path))
    shifted_affine = phase.affine.copy()
    shifted_affine[0, 3] += 1.0
    shifted_path = phase_path.parent / "shifted.nii.gz"
    shifted = nib.Nifti1Image(np.asarray(phase.dataobj), shifted_affine)
    shifted.set_qform(shifted_affine, code=1)
    shifted.set_sform(shifted_affine, code=1)
    shifted.header.set_xyzt_units("mm")
    nib.save(shifted, str(shifted_path))
    case.images["phase"] = str(shifted_path.relative_to(Path(generated["root"]) / "images"))
    with pytest.raises(GeometryError, match="field of view"):
        prepare_manifest_case(
            case, input_root=manifest.root, roots=manifest.roots, spacing_mm_ras=(0.5, 0.5, 1.0)
        )

    label_case = next(case for case in manifest.cases.values() if case.label is not None)
    label_path = manifest.roots["labels"] / label_case.label
    original = nib.load(str(label_path))
    fractional = np.asarray(original.dataobj, dtype=np.float32)
    fractional[0, 0, 0] = 0.5
    changed = nib.Nifti1Image(fractional, original.affine)
    changed.set_qform(original.affine, code=1)
    changed.set_sform(original.affine, code=1)
    changed.header.set_xyzt_units("mm")
    nib.save(changed, str(label_path))
    with pytest.raises(GeometryError, match="fractional"):
        load_nifti(label_path, categorical=True)


def test_normalization_targets_loss_and_empty_metric_conventions() -> None:
    image = np.stack([np.arange(24, dtype=np.float32).reshape(2, 3, 4) + i for i in range(3)])
    normalized, stats = normalize_channels(image)
    assert all(abs(float(channel.mean())) < 1e-6 for channel in normalized)
    assert all(abs(float(channel.std()) - 1) < 1e-6 for channel in normalized)
    assert all(not row["constant"] for row in stats)

    labels = torch.tensor([[[[0, 1], [2, 0]]]])
    regions = regions_from_labels(labels)
    assert regions.shape == (1, 2, 1, 2, 2)
    assert regions[0, 0, 0, 0, 1] == 1 and regions[0, 1, 0, 1, 0] == 1
    logits = torch.zeros((1, 2, 2, 2, 2), requires_grad=True)
    targets = regions_from_labels(torch.randint(0, 3, (1, 1, 2, 2, 2)))
    loss = bce_soft_dice_loss(logits, targets)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()

    probabilities = np.zeros((2, 2, 2, 2), dtype=np.float32)
    probabilities[1, 0, 0, 0] = 0.6
    decoded, inconsistent = decode_regions(probabilities)
    assert decoded[0, 0, 0] == 2 and inconsistent == 1
    probabilities[0, 0, 0, 1] = 0.5
    probabilities[1, 0, 0, 1] = 0.5
    decoded, inconsistent = decode_regions(probabilities)
    assert decoded[0, 0, 1] == 0 and inconsistent == 1
    empty = np.zeros((3, 3, 3), dtype=bool)
    assert binary_metrics(empty, empty, 2.0)["dice"] is None
    one_empty = empty.copy()
    one_empty[0, 0, 0] = True
    assert binary_metrics(one_empty, empty, 2.0)["dice"] == 0


def test_sliding_logits_average_full_coverage_and_prediction_is_no_clobber(tmp_path: Path) -> None:
    images = np.zeros((3, 7, 8, 9), dtype=np.float32)
    logits = sliding_window_logits(_ConstantLogitModel(), images, patch_size=(4, 5, 6), overlap=0.5)
    assert logits.shape == (2, 7, 8, 9)
    assert np.allclose(logits, 1)
    labels, inconsistent = decode_regions(1 / (1 + np.exp(-logits)))
    assert set(np.unique(labels)) == {2} and inconsistent == 0

    output = tmp_path / "output"
    output.mkdir()
    affine = np.diag([0.5, 0.5, 1.0, 1.0])
    prediction = write_prediction(
        labels, affine_mm=affine, output_root=output, relative_path="case/prediction.nii.gz"
    )
    saved = nib.load(str(prediction))
    assert saved.get_data_dtype() == np.dtype(np.uint8)
    assert np.allclose(saved.affine, affine)
    with pytest.raises(PRLError, match="overwrite"):
        write_prediction(
            labels, affine_mm=affine, output_root=output, relative_path="case/prediction.nii.gz"
        )
    with pytest.raises(PRLError):
        write_prediction(
            labels, affine_mm=affine, output_root=output, relative_path="../outside.nii.gz"
        )


def test_encoder_transfer_is_strict_and_adapts_only_stem(tmp_path: Path) -> None:
    model = _TinyCheckpointModel()
    state = model.state_dict()
    decoder_before = state["decoder.weight"].clone()
    one_channel = torch.arange(2 * 1 * 3 * 3 * 3, dtype=torch.float32).reshape(2, 1, 3, 3, 3)
    source = {
        "module.encoder.stem.conv1.conv.weight": one_channel,
        "module.encoder.stem.conv1.conv.bias": state["encoder.stem.conv1.conv.bias"],
        "module.encoder.body.weight": state["encoder.body.weight"],
        "module.encoder.body.bias": state["encoder.body.bias"],
        "module.decoder.weight": state["decoder.weight"],
    }
    path = tmp_path / "encoder.pt"
    torch.save({"state_dict": source}, path)
    result = audit_encoder_checkpoint(model, path)
    assert result["stem_adapted"] and result["encoder_tensors_loaded"] == 4
    assert torch.equal(model.encoder.stem.conv1.conv.weight, one_channel.repeat(1, 3, 1, 1, 1) / 3)
    assert torch.equal(model.decoder.weight, decoder_before)

    target_path = tmp_path / "full.pt"
    torch.save({"model_state": model.state_dict(), "metadata": {"fixture": True}}, target_path)
    clone = _TinyCheckpointModel()
    assert load_full_model(clone, target_path)["metadata"]["fixture"]
    assert all(
        torch.equal(left, right) for left, right in zip(model.parameters(), clone.parameters())
    )
    source["module.extra.weight"] = torch.zeros(1)
    torch.save({"state_dict": source}, path)
    with pytest.raises(CheckpointError, match="unknown"):
        audit_encoder_checkpoint(_TinyCheckpointModel(), path)


def test_training_checkpoint_resume_restores_optimizer_scheduler_and_rng(tmp_path: Path) -> None:
    torch.manual_seed(22)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    optimizer.zero_grad()
    model(torch.ones((1, 2))).sum().backward()
    optimizer.step()
    scheduler.step()
    metadata = {"fold": 0, "fixture": True}
    checkpoint = tmp_path / "resume.ckpt"
    save_training_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=2,
        global_step=17,
        best_score=0.4,
        metadata=metadata,
    )
    clone = nn.Linear(2, 1)
    clone_optimizer = torch.optim.AdamW(clone.parameters(), lr=1e-3)
    clone_scheduler = torch.optim.lr_scheduler.StepLR(clone_optimizer, step_size=1)
    epoch, step, score = restore_training_checkpoint(
        checkpoint,
        model=clone,
        optimizer=clone_optimizer,
        scheduler=clone_scheduler,
        expected_metadata=metadata,
    )
    assert (epoch, step, score) == (2, 17, 0.4)
    assert scheduler.state_dict() == clone_scheduler.state_dict()
    assert all(
        torch.equal(left, right) for left, right in zip(model.parameters(), clone.parameters())
    )


def test_research_split_lock_and_oof_are_metadata_only(tmp_path: Path) -> None:
    split_payload = _synthetic_splits()
    membership_path = tmp_path / "membership.json"
    membership_path.write_text(
        json.dumps({"development": split_payload["development"], "test": split_payload["test"]})
    )
    raw_path = tmp_path / "raw.json"
    processed_path = tmp_path / "processed.json"
    raw_path.write_text(json.dumps({"splits": split_payload["splits"]}))
    processed_path.write_text(raw_path.read_text())
    lock_path = tmp_path / "protocol.json"
    lock_path.write_text(
        json.dumps(
            {
                "schema": "prl-faria-protocol-lock/v1",
                "dataset": "Dataset501_PRL",
                "membership_sha256": hashlib.sha256(membership_path.read_bytes()).hexdigest(),
                "raw_splits_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                "preprocessed_splits_sha256": hashlib.sha256(
                    processed_path.read_bytes()
                ).hexdigest(),
            }
        )
    )
    folds, fingerprint = validate_research_splits(
        raw_path, membership_path, second_split_path=processed_path, protocol_lock_path=lock_path
    )
    assert len(folds) == 5 and len(fingerprint) == 64

    run_dirs = []
    manifest_hash = "a" * 64
    for fold_number, fold in enumerate(folds):
        run = tmp_path / f"fold-{fold_number}"
        run.mkdir()
        run_dirs.append(run)
        metadata = {
            "fold_number": fold_number,
            "split_fingerprint": fingerprint,
            "manifest_sha256": manifest_hash,
        }
        rows = [
            {
                "case_id": subject,
                "subject_key": subject,
                "regions": {"whole": {"dice": 0.7}, "core": {"dice": 0.5}},
            }
            for subject in sorted(fold["val"])
        ]
        (run / "run_record.json").write_text(json.dumps({"run_metadata": metadata}))
        (run / "best_validation.json").write_text(
            json.dumps(
                {
                    "schema": "prl-faria-validation/v1",
                    "fold_number": fold_number,
                    "split_fingerprint": fingerprint,
                    "cases": rows,
                }
            )
        )
    result = aggregate_oof_validation(run_dirs, folds, split_fingerprint=fingerprint)
    assert result["subject_level_oof"]["subject_count"] == 31
    assert result["unweighted_mean_across_five_folds"] == pytest.approx(0.6)
    assert result["subject_level_oof"]["region_mean_dice"]["whole"]["mean_dice"] == pytest.approx(
        0.7
    )

    with pytest.raises(SplitError, match="both split files"):
        validate_research_splits(raw_path, membership_path)


def test_final_evaluation_requires_explicit_gate_before_reading_inputs() -> None:
    from argparse import Namespace

    from prl_faria.cli import command_final_evaluate

    with pytest.raises(PRLError, match="held-out evaluation is closed"):
        command_final_evaluate(Namespace(authorize_heldout_evaluation=False))


def test_final_evaluation_locks_bind_method_config_and_all_checkpoints() -> None:
    from prl_faria.cli import _canonical_sha256, _validate_final_eval_locks

    config = load_config("A", "random")
    protocol_hash = "a" * 64
    split_fingerprint = "b" * 64
    method_hash = "c" * 64
    checkpoints = {str(index): str(index) * 64 for index in range(5)}
    method_lock = {
        "schema": "prl-faria-method-lock/v1",
        "dataset": "Dataset501_PRL",
        "protocol_lock_sha256": protocol_hash,
        "split_fingerprint": split_fingerprint,
        "config_sha256": _canonical_sha256(asdict(config)),
        "initialization": "random",
        "aggregation": "mean_logits_before_sigmoid",
        "probability_threshold": 0.5,
        "selected_by": "fictional reviewer",
        "locked_at": "fictional timestamp",
    }
    evaluation_lock = {
        "schema": "prl-faria-final-eval-lock/v1",
        "authorized": True,
        "dataset": "Dataset501_PRL",
        "aggregation": "mean_logits_before_sigmoid",
        "protocol_lock_sha256": protocol_hash,
        "split_fingerprint": split_fingerprint,
        "method_lock_sha256": method_hash,
        "config_sha256": _canonical_sha256(asdict(config)),
        "fold_checkpoint_sha256": checkpoints.copy(),
        "approved_by": "fictional approver",
        "approved_at": "fictional timestamp",
    }
    lock_args = {
        "protocol_lock_sha256": protocol_hash,
        "split_fingerprint": split_fingerprint,
        "checkpoint_sha256": checkpoints,
        "method_lock_sha256": method_hash,
        "config": config,
    }
    _validate_final_eval_locks(evaluation_lock, method_lock, **lock_args)
    evaluation_lock["fold_checkpoint_sha256"]["4"] = "d" * 64
    with pytest.raises(PRLError, match="five checkpoints"):
        _validate_final_eval_locks(evaluation_lock, method_lock, **lock_args)
