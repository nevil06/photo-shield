"""Every downloadable model PhotoShield uses, in one place.

Why: the Hugging Face cache was once deleted between sessions and nothing
recorded which revisions had been used. `scripts/fetch_models.py` downloads
these exact files, pins the revision it got, and writes
`models.lock.json` with SHA-256 checksums. The loaders read the
pinned revision from that manifest, so a later run loads the same weights.

Cache locations follow the libraries' own variables:
    Hugging Face : HF_HOME / HF_HUB_CACHE   (default ~/.cache/huggingface/hub)
    torch hub    : TORCH_HOME               (default ~/.cache/torch)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..config import ROOT, WEIGHTS_DIR

# Committed (small, no personal paths) so every clone pins the same revisions.
MANIFEST = ROOT / "models.lock.json"

# repo id -> files to download. Only what the code loads; no full checkpoints.
HF_MODELS: dict[str, dict] = {
    "vae": {
        "repo": "stabilityai/sd-vae-ft-mse",
        "allow": ["config.json", "diffusion_pytorch_model.safetensors"],
        "size_mb": 335,
        "required_for": "protection (every preset)",
    },
    "ip2p": {
        "repo": "timbrooks/instruct-pix2pix",
        # fp16 weights only (half the size); evaluate.py upcasts on CPU.
        "allow": ["model_index.json", "*/config.json", "*.fp16.safetensors",
                  "tokenizer/*", "scheduler/*", "feature_extractor/*"],
        # Revision used for the Phase 5 baseline (results/download.log).
        "revision": "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d",
        "size_mb": 2600,
        "required_for": "real-editor evaluation (photoshield.evaluate --editor ip2p)",
    },
}

LOCAL_WEIGHTS = {
    "arcface_r50": WEIGHTS_DIR / "buffalo_l" / "w600k_r50.onnx",
    "yunet": WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx",
}


def manifest() -> dict:
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def pinned_revision(key: str) -> str | None:
    """Revision recorded by fetch_models.py, else the hard-coded pin, else None (main)."""
    entry = manifest().get(key) or {}
    return entry.get("revision") or HF_MODELS.get(key, {}).get("revision")


def offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "") not in ("", "0", "false", "False")


class ModelMissingError(RuntimeError):
    """A model file is not on disk. The message says how to get it."""


def missing_hint(key: str) -> str:
    spec = HF_MODELS[key]
    return (
        f"Model '{spec['repo']}' (~{spec['size_mb']} MB, needed for {spec['required_for']}) "
        f"is not in the local cache.\nDownload it with:\n"
        f"    python scripts/fetch_models.py {key}\n"
        "(unset HF_HUB_OFFLINE for that command)."
    )


def manifest_path() -> Path:
    return MANIFEST
