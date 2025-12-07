from fastapi.testclient import TestClient
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from main import app

client = TestClient(app)


def test_ping_ok():
    r = client.get("/ping")
    assert r.status_code == 200
    data = r.json()
    assert data.get("status") == "ok"


def test_predict_text_ok():
    r = client.post("/predict_text", json={"text": "I like this course"})
    assert r.status_code == 200
    data = r.json()
    assert "label" in data
    assert "score" in data
    assert isinstance(data["score"], float)


def test_predict_text_bad_body():
    r = client.post("/predict_text", json={})
    assert r.status_code == 422
