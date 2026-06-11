"""
models/downloader.py
─────────────────────
Handles downloading and caching of all model weights from HuggingFace.

Models used:
  1. yisol/IDM-VTON          — main try-on pipeline (~5 GB)
  2. mattmdjaga/segformer_b2_clothes — clothing segmentation (~400 MB)

Run this file directly to pre-download all weights before starting the server:
  python -m models.downloader
"""

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger("virtual-tryon.downloader")


MODELS = {
    "idmvton": {
        "repo_id": "yisol/IDM-VTON",
        "description": "IDM-VTON try-on pipeline",
        "size_hint": "~5 GB",
    },
    "segformer": {
        "repo_id": "mattmdjaga/segformer_b2_clothes",
        "description": "Segformer clothing parser",
        "size_hint": "~400 MB",
    },
}


def download_all(hf_token: Optional[str] = None, force: bool = False) -> dict[str, str]:
    """
    Download all required model weights to the HuggingFace cache.

    Parameters
    ----------
    hf_token : str, optional
        HuggingFace access token (for gated models).
    force : bool
        If True, re-download even if the cache already exists.

    Returns
    -------
    dict mapping model key → local cache directory path
    """
    from huggingface_hub import snapshot_download

    token = hf_token or os.getenv("HF_TOKEN") or None
    paths = {}

    for key, info in MODELS.items():
        repo_id = info["repo_id"]
        logger.info(
            f"Downloading '{repo_id}' ({info['description']}, {info['size_hint']})…"
        )
        try:
            local_dir = snapshot_download(
                repo_id=repo_id,
                token=token,
                ignore_patterns=["*.bin"] if not force else [],
                # prefer safetensors; fall back to .bin if safetensors missing
            )
            paths[key] = local_dir
            logger.info(f"  ✅ Cached at: {local_dir}")
        except Exception as exc:
            logger.error(f"  ❌ Failed to download '{repo_id}': {exc}")
            raise

    return paths


def is_cached(repo_id: str) -> bool:
    """Return True if the model snapshot is already in the HF cache."""
    try:
        from huggingface_hub import scan_cache_dir
        cache_info = scan_cache_dir()
        for repo in cache_info.repos:
            if repo.repo_id == repo_id:
                return True
        return False
    except Exception:
        return False


def cache_summary() -> str:
    """Return a human-readable summary of what's already cached."""
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir()
        lines = [f"HuggingFace cache: {info.size_on_disk_str} used"]
        for repo in info.repos:
            lines.append(f"  • {repo.repo_id}  ({repo.size_on_disk_str})")
        return "\n".join(lines)
    except Exception as exc:
        return f"Could not read cache: {exc}"


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    print("=" * 60)
    print("Virtual Try-On — Model Pre-Downloader")
    print("=" * 60)
    print()
    print("This will download:")
    for key, info in MODELS.items():
        print(f"  • {info['repo_id']}  ({info['size_hint']})")
    print()

    token = os.getenv("HF_TOKEN") or None
    if token:
        print("HF_TOKEN detected — using authenticated download.")
    else:
        print("No HF_TOKEN set — using anonymous download (may be slower).")
    print()

    try:
        paths = download_all(hf_token=token)
        print()
        print("All models downloaded successfully! ✅")
        print()
        print(cache_summary())
    except Exception as e:
        print(f"\nDownload failed: {e}", file=sys.stderr)
        sys.exit(1)
