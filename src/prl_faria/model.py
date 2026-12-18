from __future__ import annotations

from .errors import PRLError


def build_research_model():
    """Build the audited Asparagus resenc_unet_b; never substitute a local approximation."""
    try:
        from asparagus.modules.networks.resenc_unet import resenc_unet_b
    except ImportError as exc:
        raise PRLError(
            "research model dependencies are missing; install requirements-research.txt "
            "inside this project's .venv"
        ) from exc
    return resenc_unet_b(
        dimensions="3D",
        input_channels=3,
        output_channels=2,
        deep_supervision=False,
        use_skip_connections=True,
    )
