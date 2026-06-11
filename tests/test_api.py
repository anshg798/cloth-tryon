"""
pytest test suite — all tests use a mocked pipeline, no HF Space is called.
Run: pytest tests/ -v
"""

import io
import base64
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from PIL import Image


def _make_image_bytes(color=(200, 150, 100), size=(200, 300)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    mock_pipe = MagicMock()
    mock_pipe.is_ready = True
    mock_pipe.run.return_value = Image.new("RGB", (768, 1024), color=(180, 120, 90))

    with patch("app.main.pipeline", mock_pipe):
        from app.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c, mock_pipe


class TestRoot:
    def test_root_returns_200(self, client):
        c, _ = client
        r = c.get("/")
        assert r.status_code == 200
        assert r.json()["service"] == "Virtual Try-On API"


class TestHealth:
    def test_health_returns_healthy(self, client):
        c, _ = client
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "healthy"
        assert r.json()["pipeline_ready"] is True


class TestTryOn:
    def test_successful_tryon_returns_base64(self, client):
        c, _ = client
        r = c.post("/try-on", files={
            "person_image":  ("p.jpg", _make_image_bytes(), "image/jpeg"),
            "garment_image": ("g.jpg", _make_image_bytes(), "image/jpeg"),
        }, data={"garment_type": "upper", "num_steps": "20"})

        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "success"
        assert "image_base64" in data
        assert "request_id" in data
        assert isinstance(data["processing_time_seconds"], float)

        # Verify the base64 actually decodes to a valid image
        raw = base64.b64decode(data["image_base64"])
        img = Image.open(io.BytesIO(raw))
        assert img.size == (768, 1024)

    def test_no_image_url_in_response(self, client):
        """Confirm old image_url field is gone."""
        c, _ = client
        r = c.post("/try-on", files={
            "person_image":  ("p.jpg", _make_image_bytes(), "image/jpeg"),
            "garment_image": ("g.jpg", _make_image_bytes(), "image/jpeg"),
        })
        assert r.status_code == 200
        assert "image_url" not in r.json()

    def test_invalid_content_type_rejected(self, client):
        c, _ = client
        r = c.post("/try-on", files={
            "person_image":  ("p.pdf", b"%PDF", "application/pdf"),
            "garment_image": ("g.jpg", _make_image_bytes(), "image/jpeg"),
        })
        assert r.status_code == 422

    def test_invalid_garment_type_rejected(self, client):
        c, _ = client
        r = c.post("/try-on", files={
            "person_image":  ("p.jpg", _make_image_bytes(), "image/jpeg"),
            "garment_image": ("g.jpg", _make_image_bytes(), "image/jpeg"),
        }, data={"garment_type": "shoes"})
        assert r.status_code == 422

    def test_lower_garment_type(self, client):
        c, _ = client
        r = c.post("/try-on", files={
            "person_image":  ("p.jpg", _make_image_bytes(), "image/jpeg"),
            "garment_image": ("g.jpg", _make_image_bytes(), "image/jpeg"),
        }, data={"garment_type": "lower"})
        assert r.status_code == 200

    def test_full_garment_type(self, client):
        c, _ = client
        r = c.post("/try-on", files={
            "person_image":  ("p.jpg", _make_image_bytes(), "image/jpeg"),
            "garment_image": ("g.jpg", _make_image_bytes(), "image/jpeg"),
        }, data={"garment_type": "full"})
        assert r.status_code == 200

    def test_num_steps_clamped(self, client):
        c, mock_pipe = client
        r = c.post("/try-on", files={
            "person_image":  ("p.jpg", _make_image_bytes(), "image/jpeg"),
            "garment_image": ("g.jpg", _make_image_bytes(), "image/jpeg"),
        }, data={"num_steps": "999"})
        assert r.status_code == 200
        call_kwargs = mock_pipe.run.call_args.kwargs
        assert call_kwargs["num_inference_steps"] == 50
