from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from .errors import CheckpointError

_PREFIXES = ("model.", "module.", "_orig_mod.")
_STEM = "encoder.stem.conv1.conv.weight"


def _load_payload(path: str | Path) -> dict[str, Any]:
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(
            "checkpoint could not be loaded with weights_only=True; provide a tensor-only "
            "state dict or a compatible PRL-Faria checkpoint"
        ) from exc
    if not isinstance(payload, dict):
        raise CheckpointError("checkpoint root must be a dictionary")
    return payload


def _model_state(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    for name in ("model_state", "state_dict"):
        if name in payload:
            payload = payload[name]
            break
    if not isinstance(payload, dict) or not payload:
        raise CheckpointError("checkpoint does not contain a non-empty model state dictionary")
    if any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor)
        for key, value in payload.items()
    ):
        raise CheckpointError("checkpoint model state must map string keys to tensors")
    return payload


def _canonical_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned: dict[str, torch.Tensor] = {}
    origins: dict[str, str] = {}
    for original, value in state.items():
        key = original
        while key.startswith(_PREFIXES):
            prefix = next(prefix for prefix in _PREFIXES if key.startswith(prefix))
            key = key[len(prefix) :]
        if key in cleaned:
            raise CheckpointError(
                f"checkpoint keys collide after prefix removal: {origins[key]!r}, {original!r}"
            )
        if not torch.isfinite(value).all():
            raise CheckpointError(f"checkpoint contains non-finite tensor values: {original}")
        cleaned[key] = value
        origins[key] = original
    return cleaned


def audit_encoder_checkpoint(model: torch.nn.Module, path: str | Path) -> dict[str, Any]:
    payload = _load_payload(path)
    source = _canonical_state(_model_state(payload))
    target = model.state_dict()
    expected = {key for key in target if key.startswith("encoder.")}
    if _STEM not in expected:
        raise CheckpointError(f"model does not expose the audited input stem {_STEM!r}")
    selected: dict[str, torch.Tensor] = {}
    skipped_decoder = []
    unknown = []
    for key, tensor in source.items():
        if key.startswith("decoder."):
            skipped_decoder.append(key)
            continue
        if not key.startswith("encoder.") or key not in target:
            unknown.append(key)
            continue
        if tensor.shape != target[key].shape:
            if (
                key == _STEM
                and tensor.ndim == 5
                and tensor.shape[1] == 1
                and target[key].shape[1] == 3
            ):
                tensor = tensor.repeat(1, 3, 1, 1, 1) / 3
            else:
                raise CheckpointError(
                    f"checkpoint shape mismatch for {key}: got {tuple(tensor.shape)}, "
                    f"expected {tuple(target[key].shape)}"
                )
        if tensor.shape != target[key].shape:
            raise CheckpointError(f"stem adaptation failed for {key}")
        selected[key] = tensor.to(dtype=target[key].dtype)
    if unknown:
        raise CheckpointError(f"checkpoint contains unknown or non-encoder keys: {unknown[:8]}")
    missing = sorted(expected - selected.keys())
    if missing:
        raise CheckpointError(
            f"checkpoint is missing {len(missing)} encoder tensors: {missing[:8]}"
        )

    decoder_before = {
        key: value.detach().clone() for key, value in target.items() if key.startswith("decoder.")
    }
    missing_after, unexpected_after = model.load_state_dict(selected, strict=False)
    if unexpected_after or set(missing_after) != set(target) - expected:
        raise CheckpointError(
            "partial encoder load did not leave exactly the decoder and other heads untouched"
        )
    after = model.state_dict()
    if any(not torch.equal(value, after[key]) for key, value in decoder_before.items()):
        raise CheckpointError("encoder initialization unexpectedly modified decoder tensors")
    return {
        "encoder_tensors_loaded": len(selected),
        "encoder_tensors_expected": len(expected),
        "decoder_tensors_skipped": len(skipped_decoder),
        "stem_adapted": tuple(source[_STEM].shape) != tuple(target[_STEM].shape),
    }


def load_full_model(model: torch.nn.Module, path: str | Path) -> dict[str, Any]:
    payload = _load_payload(path)
    source = _canonical_state(_model_state(payload))
    expected = model.state_dict()
    if set(source) != set(expected):
        missing = sorted(set(expected) - set(source))
        extra = sorted(set(source) - set(expected))
        raise CheckpointError(f"full model keys differ; missing={missing[:8]}, extra={extra[:8]}")
    for key, target in expected.items():
        if source[key].shape != target.shape:
            raise CheckpointError(f"full checkpoint shape mismatch for {key}")
    model.load_state_dict(source, strict=True)
    return payload


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def save_training_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    global_step: int,
    best_score: float,
    metadata: dict[str, Any],
) -> Path:
    import random

    numpy_state = __import__("numpy").random.get_state()
    payload = {
        "schema": "prl-faria-checkpoint/v1",
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_score": float(best_score),
        "metadata": metadata,
        "python_rng": random.getstate(),
        "numpy_rng_name": numpy_state[0],
        "numpy_rng_keys": torch.from_numpy(numpy_state[1].copy()),
        "numpy_rng_pos": int(numpy_state[2]),
        "numpy_rng_has_gauss": int(numpy_state[3]),
        "numpy_rng_cached_gaussian": float(numpy_state[4]),
        "torch_rng": torch.get_rng_state(),
    }
    return atomic_torch_save(payload, path)


def restore_training_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    expected_metadata: dict[str, Any],
) -> tuple[int, int, float]:
    import random

    import numpy as np

    payload = _load_payload(path)
    if payload.get("schema") != "prl-faria-checkpoint/v1":
        raise CheckpointError("resume requires a PRL-Faria full training checkpoint")
    if payload.get("metadata") != expected_metadata:
        raise CheckpointError(
            "resume checkpoint configuration, manifest, or fold fingerprint differs"
        )
    load_full_model(model, path)
    try:
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        random.setstate(payload["python_rng"])
        np.random.set_state(
            (
                payload["numpy_rng_name"],
                payload["numpy_rng_keys"].cpu().numpy(),
                payload["numpy_rng_pos"],
                payload["numpy_rng_has_gauss"],
                payload["numpy_rng_cached_gaussian"],
            )
        )
        torch.set_rng_state(payload["torch_rng"].cpu())
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise CheckpointError(
            "resume checkpoint is missing valid optimizer, scheduler, or RNG state"
        ) from exc
    return int(payload["epoch"]), int(payload["global_step"]), float(payload["best_score"])
