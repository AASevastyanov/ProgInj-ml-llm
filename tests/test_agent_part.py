from fastapi.testclient import TestClient
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from main import app, LLM_MODEL_NAMES

client = TestClient(app)


def test_agent_help_basic():
    model_name = LLM_MODEL_NAMES[0]
    r = client.post(
        "/agent_help",
        json={
            "task": "Сделай список шагов подготовки к экзамену.",
            "context": ["Экзамен по программной инженерии."],
            "model_name": model_name,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert isinstance(data["answer"], str)
    assert len(data["answer"]) > 0


def test_agent_help_bad_model():
    r = client.post(
        "/agent_help",
        json={
            "task": "Проверка",
            "model_name": "no_such_model",
        },
    )
    assert r.status_code == 400
