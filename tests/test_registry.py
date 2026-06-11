"""
tests/test_registry.py
───────────────────────
Unit tests for models/registry.py — no downloads, no GPU needed.
"""

import pytest
from models.registry import get, list_models, REGISTRY


class TestRegistry:
    def test_idmvton_exists(self):
        cfg = get("idmvton")
        assert cfg.repo_id == "yisol/IDM-VTON"

    def test_segformer_exists(self):
        cfg = get("segformer_clothes")
        assert "segformer" in cfg.repo_id.lower()

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError):
            get("nonexistent_model")

    def test_list_models_returns_all(self):
        models = list_models()
        assert len(models) == len(REGISTRY)
        keys = {m["key"] for m in models}
        assert "idmvton" in keys

    def test_list_models_serialisable(self):
        import json
        models = list_models()
        # Should not raise
        json.dumps(models)
