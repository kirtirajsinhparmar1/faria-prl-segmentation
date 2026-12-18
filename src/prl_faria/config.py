from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import PRLError

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
BASE_KEYS = {
    "schema",
    "channel_order",
    "label_values",
    "region_order",
    "input_interpolation",
    "label_interpolation",
    "normalization",
    "phase_representation",
    "patch_size",
    "batch_size",
    "microbatch_size",
    "gradient_accumulation",
    "train_steps_per_epoch",
    "validation_interval_epochs",
    "epochs",
    "learning_rate",
    "optimizer",
    "weight_decay",
    "adam_betas",
    "decoder_warmup_epochs",
    "encoder_warmup_epochs",
    "cosine_period_ratio",
    "sliding_overlap",
    "probability_threshold",
    "minimum_free_gib",
    "num_workers",
    "device",
    "precision",
    "compile",
    "remote_logging",
    "telemetry",
}


@dataclass(frozen=True)
class RunConfig:
    name: str
    spacing_mm_ras: tuple[float, float, float]
    initialization: str
    patch_size: tuple[int, int, int] = (160, 160, 160)
    epochs: int = 30
    train_steps_per_epoch: int = 250
    batch_size: int = 8
    microbatch_size: int = 1
    gradient_accumulation: int = 8
    validation_interval_epochs: int = 3
    learning_rate: float = 1e-4
    optimizer: str = "AdamW"
    weight_decay: float = 3e-5
    adam_betas: tuple[float, float] = (0.9, 0.98)
    decoder_warmup_epochs: int = 2
    encoder_warmup_epochs: int = 4
    cosine_period_ratio: float = 1.0
    sliding_overlap: float = 0.5
    probability_threshold: float = 0.5
    minimum_free_gib: float = 8.0
    num_workers: int = 0
    device: str = "cpu"
    profile: str = "research"
    precision: str = "float32"
    compile: bool = False
    remote_logging: bool = False
    telemetry: bool = False

    def validate(self) -> None:
        if self.name not in {"A", "B", "synthetic"}:
            raise PRLError(f"unknown spacing profile: {self.name}")
        if self.initialization not in {"pretrained", "random"}:
            raise PRLError("initialization must be 'pretrained' or 'random'")
        if len(self.spacing_mm_ras) != 3 or any(
            not math.isfinite(s) or s <= 0 for s in self.spacing_mm_ras
        ):
            raise PRLError("spacing_mm_ras must contain three positive millimetre values")
        if len(self.patch_size) != 3 or any(
            not isinstance(n, int) or n < 1 for n in self.patch_size
        ):
            raise PRLError("patch_size must contain three positive values")
        if self.profile == "research" and any(n % 32 for n in self.patch_size):
            raise PRLError("research patch dimensions must be multiples of 32")
        if self.epochs < 1 or self.train_steps_per_epoch < 1:
            raise PRLError("epochs and train_steps_per_epoch must be positive")
        if self.microbatch_size < 1 or self.gradient_accumulation < 1:
            raise PRLError("microbatch_size and gradient_accumulation must be positive")
        if self.microbatch_size * self.gradient_accumulation != self.batch_size:
            raise PRLError("microbatch_size × gradient_accumulation must equal batch_size")
        if self.optimizer != "AdamW":
            raise PRLError("the pinned executable configuration resolves to AdamW")
        if self.validation_interval_epochs < 1 or self.num_workers != 0:
            raise PRLError(
                "validation interval must be positive and local data workers must remain zero"
            )
        if self.decoder_warmup_epochs < 1 or self.encoder_warmup_epochs < 1:
            raise PRLError("decoder and encoder warmup periods must be positive")
        if len(self.adam_betas) != 2 or any(
            not math.isfinite(beta) or not 0 <= beta < 1 for beta in self.adam_betas
        ):
            raise PRLError("adam_betas must contain two finite values in [0,1)")
        if self.precision != "float32" or self.compile:
            raise PRLError("the deterministic Mac profile requires float32 and compile=false")
        if self.remote_logging or self.telemetry:
            raise PRLError("remote logging and telemetry are disabled for this project")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise PRLError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise PRLError("weight_decay must be finite and non-negative")
        if not 0 < self.cosine_period_ratio <= 1:
            raise PRLError("cosine_period_ratio must be in (0, 1]")
        if not 0 < self.sliding_overlap < 1:
            raise PRLError("sliding_overlap must be in (0, 1)")
        if not 0 < self.probability_threshold < 1:
            raise PRLError("probability_threshold must be in (0, 1)")
        if self.device not in {"cpu", "mps", "cuda"}:
            raise PRLError("device must be cpu, mps, or cuda")


def load_config(spacing: str, initialization: str, profile: str = "research") -> RunConfig:
    if spacing == "synthetic":
        spacing_file = CONFIG_DIR / "spacing_b.toml"
        synthetic = tomllib.loads((CONFIG_DIR / "synthetic.toml").read_text())
        profile = "synthetic"
    elif spacing in {"A", "B"}:
        spacing_file = CONFIG_DIR / f"spacing_{spacing.lower()}.toml"
        synthetic = {}
    else:
        raise PRLError(f"unknown spacing profile {spacing!r}; use A, B, or synthetic")
    common: dict[str, Any] = tomllib.loads((CONFIG_DIR / "common.toml").read_text())
    spacing_cfg = tomllib.loads(spacing_file.read_text())
    init_cfg = tomllib.loads((CONFIG_DIR / f"{initialization}.toml").read_text())
    if set(common) != BASE_KEYS:
        raise PRLError(f"unknown or missing common config keys: {sorted(set(common) ^ BASE_KEYS)}")
    expected_spacing_keys = {"name", "spacing_mm_ras"}
    if set(spacing_cfg) != expected_spacing_keys:
        raise PRLError(
            "unknown or missing spacing config keys: "
            f"{sorted(set(spacing_cfg) ^ expected_spacing_keys)}"
        )
    init_keys = (
        {"initialization", "checkpoint_name"}
        if initialization == "pretrained"
        else {"initialization"}
    )
    if set(init_cfg) != init_keys:
        raise PRLError(
            f"unknown or missing initialization config keys: {sorted(set(init_cfg) ^ init_keys)}"
        )
    synthetic_keys = (
        set(tomllib.loads((CONFIG_DIR / "synthetic.toml").read_text()))
        if spacing == "synthetic"
        else set()
    )
    allowed_synthetic_keys = BASE_KEYS | {"name", "profile", "spacing_mm_ras"}
    if synthetic_keys - allowed_synthetic_keys:
        raise PRLError(
            f"unknown synthetic config keys: {sorted(synthetic_keys - allowed_synthetic_keys)}"
        )
    merged = {**common, **spacing_cfg, **init_cfg, **synthetic}
    config = RunConfig(
        name=merged["name"] if "name" in merged else "synthetic",
        spacing_mm_ras=tuple(merged["spacing_mm_ras"]),
        initialization=merged["initialization"],
        patch_size=tuple(merged.get("patch_size", common["patch_size"])),
        epochs=merged.get("epochs", common["epochs"]),
        train_steps_per_epoch=merged.get("train_steps_per_epoch", common["train_steps_per_epoch"]),
        batch_size=merged.get("batch_size", common["batch_size"]),
        microbatch_size=merged.get("microbatch_size", common["microbatch_size"]),
        gradient_accumulation=merged.get("gradient_accumulation", common["gradient_accumulation"]),
        validation_interval_epochs=merged.get(
            "validation_interval_epochs", common["validation_interval_epochs"]
        ),
        learning_rate=merged.get("learning_rate", common["learning_rate"]),
        optimizer=merged.get("optimizer", common["optimizer"]),
        weight_decay=merged.get("weight_decay", common["weight_decay"]),
        adam_betas=tuple(merged.get("adam_betas", common["adam_betas"])),
        decoder_warmup_epochs=merged.get("decoder_warmup_epochs", common["decoder_warmup_epochs"]),
        encoder_warmup_epochs=merged.get("encoder_warmup_epochs", common["encoder_warmup_epochs"]),
        cosine_period_ratio=merged.get("cosine_period_ratio", common["cosine_period_ratio"]),
        sliding_overlap=merged.get("sliding_overlap", common["sliding_overlap"]),
        probability_threshold=merged.get("probability_threshold", common["probability_threshold"]),
        minimum_free_gib=merged.get("minimum_free_gib", common["minimum_free_gib"]),
        num_workers=merged.get("num_workers", common["num_workers"]),
        device=merged.get("device", common["device"]),
        profile=merged.get("profile", profile),
        precision=merged.get("precision", common["precision"]),
        compile=merged.get("compile", common["compile"]),
        remote_logging=merged.get("remote_logging", common["remote_logging"]),
        telemetry=merged.get("telemetry", common["telemetry"]),
    )
    config.validate()
    return config
