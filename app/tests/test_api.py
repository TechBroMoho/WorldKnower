import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from main import app

client = TestClient(app)


def png_bytes(color):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"


def test_countries():
    body = client.get("/api/countries").json()["countries"]
    assert len(body) >= 1
    assert {"country", "lat", "lon"} <= set(body[0])


def test_predict_contract():
    response = client.post("/api/predict", files=[("files", ("a.png", png_bytes("red"), "image/png"))])
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 5
    assert body["top_country"] == body["predictions"][0]["country"]
    probs = [p["probability"] for p in body["predictions"]]
    assert probs == sorted(probs, reverse=True)
    assert body["confidence"] in {"high", "medium", "low"}


def test_predict_is_deterministic():
    data = png_bytes("blue")
    first = client.post("/api/predict", files=[("files", ("a.png", data, "image/png"))]).json()
    second = client.post("/api/predict", files=[("files", ("a.png", data, "image/png"))]).json()
    assert first["predictions"] == second["predictions"]


def test_rejects_non_image():
    response = client.post("/api/predict", files=[("files", ("a.txt", b"hello", "text/plain"))])
    assert response.status_code == 400


def test_rejects_oversize():
    response = client.post("/api/predict", files=[("files", ("a.png", b"0" * (10 * 1024 * 1024 + 5), "image/png"))])
    assert response.status_code == 413


def test_multiple_photos_are_combined():
    files = [("files", (f"{i}.png", png_bytes(color), "image/png")) for i, color in enumerate(["red", "green", "blue"])]
    body = client.post("/api/predict", files=files).json()
    assert body["photo_count"] == 3
    assert len(body["photos"]) == 3
    assert 1 <= body["agreement"] <= 3
    probs = [p["probability"] for p in body["predictions"]]
    assert probs == sorted(probs, reverse=True)


def test_single_photo_matches_itself():
    body = client.post("/api/predict", files=[("files", ("a.png", png_bytes("red"), "image/png"))]).json()
    assert body["photo_count"] == 1
    assert body["agreement"] == 1
    assert body["photos"][0]["top_country"] == body["top_country"]


def test_too_many_photos_rejected():
    files = [("files", (f"{i}.png", png_bytes("red"), "image/png")) for i in range(9)]
    assert client.post("/api/predict", files=files).status_code == 400


def test_bad_photo_is_named():
    files = [("files", ("a.png", png_bytes("red"), "image/png")), ("files", ("b.txt", b"nope", "text/plain"))]
    response = client.post("/api/predict", files=files)
    assert response.status_code == 400
    assert "Photo 2" in response.json()["detail"]
