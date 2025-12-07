from fastapi.testclient import TestClient
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from main import app, LLM_MODEL_NAMES

client = TestClient(app)


def test_llm_ok():
    model_name = LLM_MODEL_NAMES[0]
    r = client.post(
        "/llm",
        json={
            "model_name": model_name,
            "prompt": "2+2=",
            "max_new_tokens": 5,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["model_name"] == model_name
    assert isinstance(data["text"], str)
    assert len(data["text"]) > 0


def test_llm_unknown_model():
    r = client.post(
        "/llm",
        json={
            "model_name": "some-strange-model",
            "prompt": "hi",
            "max_new_tokens": 5,
        },
    )
    assert r.status_code == 400
