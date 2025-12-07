from typing import List, Optional, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline


app = FastAPI(title="student-ml-llm-agent")


def run_text_model(text: str) -> Dict[str, float]:
    t = text.lower()
    positive_words = ["good", "like", "love", "нравится", "круто", "отлично"]
    if any(w in t for w in positive_words):
        label = "POSITIVE"
    else:
        label = "NEGATIVE"
    return {"label": label, "score": 0.9}


LLM_MODEL_NAMES = [
    "sshleifer/tiny-gpt2",
    "distilgpt2",
]

llm_pipes: Dict[str, object] = {}


class TextIn(BaseModel):
    text: str


class PredictOut(BaseModel):
    label: str
    score: float


@app.get("/ping")
def ping():
    return {"status": "ok"}


@app.post("/predict_text", response_model=PredictOut)
def predict_text(body: TextIn):
    try:
        raw = run_text_model(body.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"model error: {e!r}")
    label = raw.get("label", "")
    score = float(raw.get("score", 0.0))
    return PredictOut(label=label, score=score)



def get_llm_pipe(model_name: str):
    if model_name not in LLM_MODEL_NAMES:
        raise ValueError("unknown model name")
    if model_name not in llm_pipes:
        llm_pipes[model_name] = pipeline("text-generation", model=model_name)
    return llm_pipes[model_name]


class LlmIn(BaseModel):
    model_name: str
    prompt: str
    max_new_tokens: int = 64


class LlmOut(BaseModel):
    model_name: str
    text: str


@app.post("/llm", response_model=LlmOut)
def call_llm(body: LlmIn):
    if body.model_name not in LLM_MODEL_NAMES:
        raise HTTPException(status_code=400, detail="unknown llm")
    try:
        pipe = get_llm_pipe(body.model_name)
        result = pipe(
            body.prompt,
            max_new_tokens=body.max_new_tokens,
            do_sample=True,
            temperature=0.7,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"llm error: {e!r}")
    text = result[0]["generated_text"]
    return LlmOut(model_name=body.model_name, text=text)


class AgentIn(BaseModel):
    task: str
    context: Optional[List[str]] = None
    model_name: str = "sshleifer/tiny-gpt2"


class AgentOut(BaseModel):
    answer: str


class StudentAgent:
    def __init__(self, default_model: str):
        if default_model not in LLM_MODEL_NAMES:
            raise ValueError("bad default model")
        self.default_model = default_model
        self.memory: List[str] = []

    def add_context(self, items: List[str]):
        self.memory.extend(items)
        self.memory = self.memory[-10:]

    def make_prompt(self, task: str) -> str:
        intro = "Ты помогаешь студенту по программной инженерии. Отвечай по шагам и без воды."
        if self.memory:
            ctx = "\n".join(self.memory)
            ctx_block = "\nКонтекст:\n" + ctx + "\n"
        else:
            ctx_block = "\n"
        prompt = intro + ctx_block + "\nЗадание:\n" + task + "\nОтвет:\n"
        return prompt

    def run(self, task: str, model_name: Optional[str] = None) -> str:
        name = model_name or self.default_model
        if name not in LLM_MODEL_NAMES:
            raise ValueError("bad model for agent")
        prompt = self.make_prompt(task)
        pipe = get_llm_pipe(name)
        out = pipe(prompt, max_new_tokens=128, do_sample=True, temperature=0.7)
        text = out[0]["generated_text"]
        return text


agent = StudentAgent(default_model="sshleifer/tiny-gpt2")


@app.post("/agent_help", response_model=AgentOut)
def agent_help(body: AgentIn):
    if body.context:
        agent.add_context(body.context)
    try:
        answer = agent.run(body.task, model_name=body.model_name)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"agent error: {e!r}")
    return AgentOut(answer=answer)
