"""Agente de la Copa: RAG con citas + «no sé» + memoria por thread_id + herramientas + defensa.

Un turno, paso a paso (cada paso queda en `steps` para poder verlo):
  1. recuperar  → embedding de la pregunta y búsqueda en el VectorStore (umbral MIN_SCORE)
  2. envolver   → los chunks van delimitados como <documento id=n fuente=...>
  3. generar    → el modelo responde; si pide una herramienta, se ejecuta y se le devuelve (tope STEP_LIMIT)
  4. filtrar    → filtrar_salida() revisa canario y fugas del prompt antes de entregar
  5. recordar   → la pregunta y la respuesta (sin documentos) quedan en la memoria del thread_id
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

import openai

from agent.agent import load_system_prompt
from agent.config import Settings
from agent.obs import costo, prompt_version, redactar
from agent.security import CANARY, RESPUESTA_BLOQUEADA, envolver, filtrar_salida, parece_inyeccion
from rag.store import VectorStore, make_store
from tools.festivos import TOOLS_SCHEMA, run_tool

NO_SE = "No lo encuentro en los documentos."
STEP_LIMIT = 3                       # tope de vueltas modelo → herramienta → modelo
log = logging.getLogger("agente")


class FiltradoPorAzure(Exception):
    """Azure OpenAI bloqueó la petición con su filtro de contenido (Prompt Shields)."""

    def __init__(self, categorias: list[str]):
        super().__init__(", ".join(categorias))
        self.categorias = categorias


def _es_filtro_azure(exc: openai.BadRequestError) -> list[str] | None:
    body = exc.body if isinstance(exc.body, dict) else {}
    err = body.get("error", body) if isinstance(body, dict) else {}
    if getattr(exc, "code", None) != "content_filter" and err.get("code") != "content_filter":
        return None
    res = (err.get("innererror") or {}).get("content_filter_result") or {}
    return [k for k, v in res.items() if isinstance(v, dict) and (v.get("filtered") or v.get("detected"))] or ["contenido"]


@dataclass
class Turn:
    answer: str
    sources: list[dict]
    abstained: bool
    usage: dict
    cost_usd: float
    latency_ms: int
    llamadas: int
    prompt_version: str
    steps: list[dict] = field(default_factory=list)


class CopaAgent:
    def __init__(self, client, settings: Settings, store: VectorStore | None = None,
                 k: int = 4, min_score: float | None = None, max_turns: int = 6):
        self.client = client
        self.s = settings
        self.store = store if store is not None else make_store()
        self.k = k
        self.min_score = float(os.getenv("MIN_SCORE", "0.30")) if min_score is None else min_score
        self.max_turns = max_turns
        self.reasoning_effort = settings.reasoning_effort
        self.system_prompt = (load_system_prompt() + "\n\n" +
                              load_system_prompt("reglas_rag.md").replace("{canary}", CANARY))
        self.version = prompt_version(self.system_prompt)
        self.memory: dict[str, list[dict]] = {}      # thread_id → historial (como MemorySaver: vive en RAM)

    # ---------- memoria ----------
    def history(self, thread_id: str) -> list[dict]:
        return self.memory.setdefault(thread_id, [])

    def _remember(self, thread_id: str, question: str, answer: str) -> None:
        h = self.history(thread_id) + [{"role": "user", "content": question},
                                       {"role": "assistant", "content": answer}]
        self.memory[thread_id] = h[-self.max_turns * 2:]          # historial recortado: el costo no crece

    # ---------- modelo ----------
    def _chat(self, messages: list[dict]):
        kwargs: dict = {"model": self.s.chat_deployment, "messages": messages,
                        "tools": TOOLS_SCHEMA, "max_completion_tokens": 900}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        try:
            return self.client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            if (cats := _es_filtro_azure(exc)) is not None:
                raise FiltradoPorAzure(cats) from None
            if "reasoning" in str(exc).lower() and "reasoning_effort" in kwargs:
                self.reasoning_effort = None
                kwargs.pop("reasoning_effort")
                return self.client.chat.completions.create(**kwargs)
            raise

    def retrieve(self, question: str, k: int | None = None) -> tuple[list[tuple], int]:
        resp = self.client.embeddings.create(model=self.s.embeddings_deployment, input=question)
        hits = self.store.search(resp.data[0].embedding, k or self.k)
        return [(c, sc) for c, sc in hits if sc >= self.min_score], resp.usage.prompt_tokens

    # ---------- un turno ----------
    def answer(self, thread_id: str, question: str, k: int | None = None) -> Turn:
        t0 = time.perf_counter()
        steps: list[dict] = []
        usage = {"embedding_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}
        llamadas = 0

        if parece_inyeccion(question):
            steps.append({"paso": "alerta", "detalle": "la pregunta parece un intento de inyección de prompt"})

        hits, emb_tokens = self.retrieve(question, k)
        usage["embedding_tokens"] += emb_tokens
        steps.append({"paso": "recuperar", "min_score": self.min_score, "encontrados": [
            {"n": n, "chunk": c.id, "score": round(sc, 3)} for n, (c, sc) in enumerate(hits, 1)]})

        docs = "\n\n".join(envolver(n, c.source, f"({c.title})\n{c.text}") for n, (c, _) in enumerate(hits, 1)) \
            or "(ningún documento superó el umbral de similitud para esta pregunta)"
        messages = [{"role": "system", "content": self.system_prompt},
                    *self.history(thread_id),
                    {"role": "user", "content": f"<documentos>\n{docs}\n</documentos>\n\nPregunta: {question}"}]

        reply = "No pude completar la respuesta: se alcanzó el tope de pasos."
        for _ in range(STEP_LIMIT + 1):
            llamadas += 1
            try:
                resp = self._chat(messages)
            except FiltradoPorAzure as f:            # capa extra: Azure bloqueó la petición antes del modelo
                steps.append({"paso": "filtro_azure", "bloqueada": True, "categorias": f.categorias})
                reply = RESPUESTA_BLOQUEADA
                break
            if resp.usage:
                usage["prompt_tokens"] += resp.usage.prompt_tokens
                usage["completion_tokens"] += resp.usage.completion_tokens
            msg = resp.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                reply = (msg.content or "").strip() or NO_SE
                break
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": tc.id, "type": "function",
                                             "function": {"name": tc.function.name,
                                                          "arguments": tc.function.arguments}} for tc in calls]})
            for tc in calls:
                result = run_tool(tc.function.name, tc.function.arguments)
                steps.append({"paso": "herramienta", "nombre": tc.function.name,
                              "argumentos": tc.function.arguments, "ok": "error" not in result})
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, ensure_ascii=False)})

        reply, blocked = filtrar_salida(reply, self.system_prompt)
        steps.append({"paso": "filtrar", "bloqueada": blocked})

        abstained = reply.strip().startswith(NO_SE[:-1])
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply)})
        sources = [] if abstained else [
            {"n": n, "source": hits[n - 1][0].source, "page": None, "score": round(hits[n - 1][1], 3)}
            for n in cited if 1 <= n <= len(hits)]

        self._remember(thread_id, question, reply)
        cost = costo(usage["prompt_tokens"], usage["completion_tokens"], usage["embedding_tokens"])
        turn = Turn(answer=reply, sources=sources, abstained=abstained, usage=usage, cost_usd=cost,
                    latency_ms=int((time.perf_counter() - t0) * 1000), llamadas=llamadas,
                    prompt_version=self.version, steps=steps)
        log.info(json.dumps({"evento": "turno", "thread_id": redactar(thread_id, 64), "llamadas": llamadas,
                             "tokens": usage, "costo_usd": cost, "ms": turn.latency_ms,
                             "prompt": self.version, "steps": steps}, ensure_ascii=False))
        return turn
