import io
import os
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.main import app  # noqa: E402
from app.core.auth import API_KEY  # noqa: E402

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


HEADERS = {"X-API-Key": API_KEY}


def _png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_root_health(client):
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "running"
    assert all(body["models_ready"].values()), body["models_ready"]


def test_auth_required(client):
    resp = client.get("/dashboard/stats")
    assert resp.status_code in (401, 422)  # missing header


def test_classify_product(client):
    img = np.full((64, 64, 3), (40, 160, 60), dtype=np.uint8)  # groceries-like green
    files = {"file": ("product.png", _png_bytes(img), "image/png")}
    resp = client.post("/classify-product", headers=HEADERS, files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert "category" in body
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["all_scores"]) == 5


def test_recognize_face_no_face(client):
    img = np.full((100, 100, 3), 128, dtype=np.uint8)
    files = {"file": ("blank.png", _png_bytes(img), "image/png")}
    resp = client.post("/recognize-face", headers=HEADERS, files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["recognized"] is False


def test_analyze_sentiment_positive(client):
    resp = client.post("/analyze-sentiment", headers=HEADERS,
                        json={"text": "This product is amazing and works perfectly, highly recommend!"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sentiment"] in {"positive", "negative", "neutral"}
    assert 0.0 <= body["confidence"] <= 1.0


def test_analyze_sentiment_negative(client):
    resp = client.post("/analyze-sentiment", headers=HEADERS,
                        json={"text": "Terrible quality, it broke immediately and customer service was awful."})
    assert resp.status_code == 200
    assert resp.json()["sentiment"] == "negative"


def test_chatbot_store_hours(client):
    resp = client.post("/chatbot", headers=HEADERS, json={"message": "What are your store hours?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["matched_intent"] == "store_hours"
    assert "reply" in body


def test_chatbot_unknown_message(client):
    resp = client.post("/chatbot", headers=HEADERS, json={"message": "asdkjqwlekj random gibberish zzxcv"})
    assert resp.status_code == 200


def test_dashboard_stats(client):
    resp = client.get("/dashboard/stats", headers=HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    assert "total_visits" in body
    assert "sentiment_breakdown" in body
