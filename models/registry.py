"""
models/registry.py
───────────────────
Single source of truth for all model identifiers and their inference configs.
Import from here instead of hardcoding repo IDs across the codebase.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ModelConfig:
    repo_id: str
    description: str
    size_gb: float
    license: str
    commercial_use: bool
    default_steps: int = 30
    default_guidance: float = 2.0
    target_width: int = 768
    target_height: int = 1024
    requires_token: bool = False
    notes: str = ""


# ── Registered models ─────────────────────────────────────────────────────────

REGISTRY: dict[str, ModelConfig] = {
    # ── Primary: IDM-VTON ──────────────────────────────────────────────────
    "idmvton": ModelConfig(
        repo_id="yisol/IDM-VTON",
        description="IDM-VTON – Improving Diffusion Models for Authentic Virtual Try-On (ECCV 2024)",
        size_gb=5.2,
        license="CC BY-NC-SA 4.0",
        commercial_use=False,
        default_steps=30,
        default_guidance=2.0,
        target_width=768,
        target_height=1024,
        notes="Best quality. Non-commercial only. Uses dual SDXL UNets.",
    ),

    # ── Alternative: CatVTON ──────────────────────────────────────────────
    # Lighter model (899M params), ICLR 2025, also CC BY-NC-SA 4.0
    # Swap MODEL_ID env var to use this instead.
    "catvton": ModelConfig(
        repo_id="zhengchong/CatVTON",
        description="CatVTON – Concatenation Is All You Need (ICLR 2025)",
        size_gb=3.4,
        license="CC BY-NC-SA 4.0",
        commercial_use=False,
        default_steps=50,
        default_guidance=2.5,
        target_width=768,
        target_height=1024,
        notes="Lighter than IDM-VTON. Needs < 8 GB VRAM at 1024×768.",
    ),

    # ── Masking: Segformer ────────────────────────────────────────────────
    "segformer_clothes": ModelConfig(
        repo_id="mattmdjaga/segformer_b2_clothes",
        description="Segformer B2 – clothing region segmentation",
        size_gb=0.4,
        license="Apache 2.0",
        commercial_use=True,
        notes="17-class clothing parser used for automatic mask generation.",
    ),
}


def get(key: str) -> ModelConfig:
    """Look up a model config by key. Raises KeyError if not found."""
    if key not in REGISTRY:
        raise KeyError(
            f"Model '{key}' not in registry. Available: {list(REGISTRY.keys())}"
        )
    return REGISTRY[key]


def list_models() -> list[dict]:
    """Return a list of model info dicts (safe for JSON serialisation)."""
    return [
        {
            "key": k,
            "repo_id": v.repo_id,
            "description": v.description,
            "size_gb": v.size_gb,
            "license": v.license,
            "commercial_use": v.commercial_use,
        }
        for k, v in REGISTRY.items()
    ]
