"""Comprehensive test suite for the AI Skin Disease Detection App."""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# ---------------------------------------------------------------------------
# App client
# ---------------------------------------------------------------------------
from main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_png(width: int = 64, height: int = 64, colour: tuple = (120, 80, 60)) -> bytes:
    """Return in-memory PNG bytes."""
    img = Image.new("RGB", (width, height), color=colour)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg(width: int = 64, height: int = 64) -> bytes:
    img = Image.new("RGB", (width, height), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Health endpoint
# ---------------------------------------------------------------------------
class TestHealth:
    def test_health_status(self):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "device" in body
        assert body["device"] in ("cpu", "cuda")

    def test_health_has_demo_mode_key(self):
        r = client.get("/health")
        assert "demo_mode" in r.json()


# ---------------------------------------------------------------------------
# 2. Serve UI
# ---------------------------------------------------------------------------
class TestUI:
    def test_root_returns_html(self):
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert b"AI Skin Disease Detection" in r.content

    def test_root_contains_tailwind(self):
        r = client.get("/")
        assert b"tailwind" in r.content.lower()


# ---------------------------------------------------------------------------
# 3. Doctors logic
# ---------------------------------------------------------------------------
class TestDoctors:
    def test_returns_list(self):
        from doctors import suggest_doctors
        docs = suggest_doctors("Acne")
        assert isinstance(docs, list)
        assert 1 <= len(docs) <= 3

    def test_all_fields_present(self):
        from doctors import suggest_doctors
        for doc in suggest_doctors("Eczema"):
            for key in ("name", "specialty", "city", "rating", "phone", "clinic"):
                assert key in doc

    def test_city_filter_prefers_match(self):
        from doctors import suggest_doctors
        docs = suggest_doctors("Acne", city="Mumbai")
        cities = [d["city"] for d in docs]
        assert "Mumbai" in cities, "City filter should surface Mumbai doctors first"

    def test_no_city_still_returns_doctors(self):
        from doctors import suggest_doctors
        docs = suggest_doctors("Psoriasis", city=None)
        assert len(docs) >= 1

    def test_unknown_condition_returns_doctors(self):
        from doctors import suggest_doctors
        docs = suggest_doctors("Unknown Rare Condition")
        assert isinstance(docs, list)
        assert len(docs) >= 1

    def test_suspicious_lesion_prefers_oncology(self):
        from doctors import suggest_doctors, DOCTORS
        # Ensure at least one oncology doctor exists in the dataset
        has_oncology = any("oncology" in d["specialty"].lower() for d in DOCTORS)
        assert has_oncology, "Dataset should have an oncology specialist"
        docs = suggest_doctors("Suspicious lesion")
        specialties_lower = [d["specialty"].lower() for d in docs]
        assert any("oncology" in s for s in specialties_lower)


# ---------------------------------------------------------------------------
# 4. Predictor — image validation
# ---------------------------------------------------------------------------
class TestPredictor:
    def test_valid_png_returns_dict(self):
        from predictor import predict_skin_disease, CLASSES
        result = predict_skin_disease(_make_png())
        assert isinstance(result, dict)
        for key in ("disease", "confidence", "severity", "summary", "precautions",
                    "specialty_needed", "demo_mode", "device"):
            assert key in result
        assert result["disease"] in CLASSES

    def test_confidence_range(self):
        from predictor import predict_skin_disease
        result = predict_skin_disease(_make_png())
        assert 0.0 <= result["confidence"] <= 100.0

    def test_valid_jpeg_accepted(self):
        from predictor import predict_skin_disease
        result = predict_skin_disease(_make_jpeg())
        assert "disease" in result

    def test_invalid_bytes_raises_value_error(self):
        from predictor import predict_skin_disease
        with pytest.raises(ValueError, match="Cannot identify"):
            predict_skin_disease(b"not an image at all!!")

    def test_oversized_image_raises_value_error(self):
        from predictor import predict_skin_disease
        big = b"x" * (5 * 1024 * 1024 + 1)
        with pytest.raises(ValueError, match="5 MB"):
            predict_skin_disease(big)

    def test_device_field_valid(self):
        from predictor import predict_skin_disease
        result = predict_skin_disease(_make_png())
        assert result["device"] in ("cpu", "cuda")

    def test_precautions_is_list_of_strings(self):
        from predictor import predict_skin_disease
        result = predict_skin_disease(_make_png())
        assert isinstance(result["precautions"], list)
        assert all(isinstance(p, str) for p in result["precautions"])


# ---------------------------------------------------------------------------
# 5. POST /api/analyze — end-to-end
# ---------------------------------------------------------------------------
class TestAnalyzeEndpoint:
    def test_analyze_png_200(self):
        png = _make_png()
        r = client.post("/api/analyze", files={"file": ("skin.png", png, "image/png")})
        assert r.status_code == 200

    def test_analyze_response_fields(self):
        png = _make_png()
        r = client.post("/api/analyze", files={"file": ("skin.png", png, "image/png")})
        body = r.json()
        for key in ("disease", "confidence", "severity", "summary", "precautions",
                    "specialty_needed", "demo_mode", "device", "disclaimer", "doctors"):
            assert key in body, f"Missing key: {key}"

    def test_analyze_disclaimer_text(self):
        png = _make_png()
        r = client.post("/api/analyze", files={"file": ("skin.png", png, "image/png")})
        assert "disclaimer" in r.json()["disclaimer"].lower() or "not a substitute" in r.json()["disclaimer"].lower()

    def test_analyze_with_city(self):
        png = _make_png()
        r = client.post(
            "/api/analyze",
            files={"file": ("skin.png", png, "image/png")},
            data={"city": "Delhi"},
        )
        assert r.status_code == 200
        body = r.json()
        assert "doctors" in body
        assert isinstance(body["doctors"], list)

    def test_analyze_bad_file_returns_400(self):
        garbage = b"this is not an image"
        r = client.post("/api/analyze", files={"file": ("bad.png", garbage, "image/png")})
        assert r.status_code == 400

    def test_analyze_oversized_returns_400(self):
        big = b"x" * (5 * 1024 * 1024 + 1)
        r = client.post("/api/analyze", files={"file": ("big.png", big, "image/png")})
        assert r.status_code == 400

    def test_analyze_jpeg_200(self):
        jpeg = _make_jpeg()
        r = client.post("/api/analyze", files={"file": ("skin.jpg", jpeg, "image/jpeg")})
        assert r.status_code == 200

    def test_doctors_list_length(self):
        png = _make_png()
        r = client.post("/api/analyze", files={"file": ("skin.png", png, "image/png")})
        docs = r.json()["doctors"]
        assert 1 <= len(docs) <= 3
