"""Servidor simulado de Azure OpenAI v1 para probar sin gastar ni tener cuenta.

Reglas del simulador:
  - llave 'bad'            → 401
  - deployment 'missing'   → 404 DeploymentNotFound
  - deployment 'throttled' → 429
  - deployment 'notemp'    → 400 si llega temperature
  - deployment 'noreason'  → 400 si llega reasoning_effort
"""
from __future__ import annotations

import json
import socket
import threading
import time

import uvicorn
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()


def _err(status: int, code: str, msg: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": msg}})


def _guard(auth: str | None, model: str, body: dict):
    if (auth or "").removeprefix("Bearer ").strip() == "bad":
        return _err(401, "401", "Access denied due to invalid subscription key.")
    if model == "missing":
        return _err(404, "DeploymentNotFound", "The API deployment for this resource does not exist.")
    if model == "throttled":
        return _err(429, "429", "Rate limit exceeded. Retry after 60 seconds.")
    if model == "notemp" and "temperature" in body:
        return _err(400, "unsupported_parameter",
                    "Unsupported parameter: 'temperature' is not supported with this model.")
    if model == "noreason" and "reasoning_effort" in body:
        return _err(400, "unsupported_parameter",
                    "Unrecognized request argument supplied: reasoning_effort")
    return None


@app.post("/openai/v1/chat/completions")
async def chat(request: Request, authorization: str | None = Header(default=None)):
    body = await request.json()
    model = body.get("model", "")
    if (e := _guard(authorization, model, body)) is not None:
        return e
    last = body["messages"][-1]["content"]
    turns = sum(1 for m in body["messages"] if m["role"] == "user")
    text = f"eco[{turns}]: {last}"
    usage = {"prompt_tokens": 10 * len(body["messages"]), "completion_tokens": 5, "total_tokens": 10 * len(body["messages"]) + 5}
    if body.get("stream"):
        def gen():
            for i, word in enumerate(text.split(" ")):
                piece = word if i == 0 else " " + word
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                         "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: " + json.dumps({"id": "c", "object": "chat.completion.chunk", "created": int(time.time()),
                                         "model": model, "choices": [], "usage": usage}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return {"id": "c", "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage}


@app.post("/openai/v1/embeddings")
async def embeddings(request: Request, authorization: str | None = Header(default=None)):
    body = await request.json()
    if (e := _guard(authorization, body.get("model", ""), body)) is not None:
        return e
    items = body["input"] if isinstance(body["input"], list) else [body["input"]]
    return {"object": "list", "model": body["model"],
            "data": [{"object": "embedding", "index": i, "embedding": [0.01] * 1536} for i, _ in enumerate(items)],
            "usage": {"prompt_tokens": 3, "total_tokens": 3}}


def start() -> str:
    """Arranca el simulador en un puerto libre y devuelve su URL base (sin /openai/v1)."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}"
