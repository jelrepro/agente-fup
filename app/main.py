"""API del agente.

GET  /                    → página de chat de ADA
GET  /healthz              → {"status","team"} · ?deep=true prueba el modelo y la base (503 si falla)
POST /chat                 → {"question","thread_id","k"} → respuesta con citas · headers X-Cost-USD y X-Tokens
GET  /metrics              → peticiones, costo p50/p95, ms p50/p95, versiones de prompt
Códigos: 422 pediste mal · 401 falta X-App-Token (si APP_TOKEN está configurado) · 503 sin índice · 502 falló Azure
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from functools import lru_cache
from pathlib import Path

import openai
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from agent.config import Settings
from agent.obs import Metricas

logging.basicConfig(level=logging.INFO, format="%(message)s")   # una línea JSON por request en los logs
log = logging.getLogger("api")

app = FastAPI(title="ADA · Asistente Digital Académico de la FUP")
STATIC = Path(__file__).resolve().parent / "static"
metricas = Metricas()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    thread_id: str = Field(default="default", min_length=1, max_length=64, pattern=r"^[\w.\-]+$")
    k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    n: int
    source: str
    page: int | None = None
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    thread_id: str
    usage: dict
    cost_usd: float
    latency_ms: int
    steps: list[dict]


@lru_cache(maxsize=1)
def get_agent():
    from agent.copa import CopaAgent
    from agent.llm import make_client
    s = Settings.from_env()
    return CopaAgent(make_client(s), s)


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    linea = {"rid": rid, "method": request.method, "path": request.url.path, "status": response.status_code,
             "ms": round((time.perf_counter() - t0) * 1000, 1)}
    if "X-Cost-USD" in response.headers:
        linea["costo_usd"] = float(response.headers["X-Cost-USD"])
    log.info(json.dumps(linea))
    return response


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/healthz")
def healthz(deep: bool = False):
    s = Settings.from_env()
    body = {"status": "ok", "team": s.team_name}
    if not deep:
        return body
    agent = get_agent()
    body["store"] = type(agent.store).__name__.replace("Store", "").lower()
    body["chunks"] = agent.store.count()
    try:
        agent.client.embeddings.create(model=s.embeddings_deployment, input="ping")
        body["model"] = "ok"
    except Exception as exc:  # noqa: BLE001 - se reporta el tipo, nunca la llave
        body["model"] = f"error: {type(exc).__name__}"
    if body["model"] != "ok" or body["chunks"] == 0:
        body["status"] = "error"
        return JSONResponse(status_code=503, content=body)
    return body


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, response: Response, x_app_token: str | None = Header(default=None)):
    token = os.getenv("APP_TOKEN")
    if token and x_app_token != token:
        raise HTTPException(401, "Falta o no coincide el encabezado X-App-Token.")
    agent = get_agent()
    if agent.store.count() == 0:
        raise HTTPException(503, "No hay índice. Corre primero: python -m rag.ingest")
    try:
        t = agent.answer(req.thread_id, req.question, req.k)
    except openai.APIError as exc:
        raise HTTPException(502, f"Azure OpenAI falló: {type(exc).__name__}") from None
    metricas.registrar(t.cost_usd, t.latency_ms, t.prompt_version)
    response.headers["X-Cost-USD"] = f"{t.cost_usd:.6f}"
    response.headers["X-Tokens"] = f"{t.usage['prompt_tokens']}+{t.usage['completion_tokens']}"
    return ChatResponse(answer=t.answer, sources=t.sources, thread_id=req.thread_id, usage=t.usage,
                        cost_usd=t.cost_usd, latency_ms=t.latency_ms, steps=t.steps)


@app.get("/metrics")
def metrics() -> dict:
    return metricas.resumen()
