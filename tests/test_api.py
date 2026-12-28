from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

SAMPLE = Path(__file__).parent / "sample.jpg"


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_rejects_bad_file():
    with TestClient(app) as client:
        response = client.post(
            "/predict", files={"file": ("notes.txt", b"not an image")}
        )

    assert response.status_code == 400


def test_predict_returns_detections():
    with TestClient(app) as client:
        response = client.post(
            "/predict", files={"file": ("sample.jpg", SAMPLE.read_bytes())}
        )

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == len(data["detections"])
    assert data["total"] > 0