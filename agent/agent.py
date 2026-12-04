"""Lab 1 · Tu primer agente — rama s1-start.

Completa los TODO en orden. La guía paso a paso está en docs/lab1.md.
  BASE   messages() y ask()
  RETO   _track() y _trim()
  EXTRA  ask_stream() y omitir temperature cuando el modelo no la acepta
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import openai

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_system_prompt(name: str = "system.md") -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Agent:
    client: object
    deployment: str
    system_prompt: str
    temperature: float | None = 0.3
    reasoning_effort: str | None = None   # p. ej. 'minimal' en gpt-5-mini
    max_turns: int = 6
    history: list[dict] = field(default_factory=list)
    last_usage: Usage = field(default_factory=Usage)
    total_usage: Usage = field(default_factory=Usage)

    # ---------- BASE ----------
    def messages(self) -> list[dict]:
        # TODO BASE-1: devuelve [mensaje de sistema] + self.history
        #   el mensaje de sistema es {"role": "system", "content": self.system_prompt}
        return [{"role": "system", "content": self.system_prompt}] + self.history

    def ask(self, user_text: str) -> str:
        # TODO BASE-2:
        #   1. agrega {"role": "user", "content": user_text} a self.history
        #   2. response = self._create(stream=False)
        #   3. reply = response.choices[0].message.content
        #   4. agrega {"role": "assistant", "content": reply} a self.history
        #   5. (RETO) self._track(response.usage) y self._trim()
        #   6. return reply
        self.history.append({"role": "user", "content": user_text})
        response = self._create(stream=False)
        reply = response.choices[0].message.content
        self.history.append({"role": "assistant", "content": reply})
        self._track(response.usage)
        self._trim()
        return reply

    # ---------- RETO ----------
    def _track(self, usage) -> None:
        # TODO RETO-1: guarda Usage(usage.prompt_tokens, usage.completion_tokens) en self.last_usage
        #   y suma esos valores a self.total_usage
        self.last_usage = Usage(usage.prompt_tokens, usage.completion_tokens)
        self.total_usage.prompt_tokens += usage.prompt_tokens
        self.total_usage.completion_tokens += usage.completion_tokens

    def _trim(self) -> None:
        # TODO RETO-2: conserva solo los últimos self.max_turns * 2 mensajes de self.history
        self.history = self.history[-self.max_turns * 2:]

    # ---------- EXTRA ----------
    def ask_stream(self, user_text: str) -> Iterator[str]:
        # TODO EXTRA-1: como ask(), pero con self._create(stream=True).
        #   Recorre el stream: cada chunk trae chunk.choices[0].delta.content (puede ser None)
        #   y el último trae chunk.usage. Haz yield de cada pedazo y guarda la respuesta completa.
        self.history.append({"role": "user", "content": user_text})
        parts: list[str] = []
        for chunk in self._create(stream=True):
            if chunk.choices and chunk.choices[0].delta.content:
                piece = chunk.choices[0].delta.content
                parts.append(piece)
                yield piece
            if getattr(chunk, "usage", None):
                self._track(chunk.usage)
        self.history.append({"role": "assistant", "content": "".join(parts)})
        self._trim()

    def reset(self) -> None:
        self.history.clear()

    def _create(self, stream: bool):
        kwargs: dict = {"model": self.deployment, "messages": self.messages(), "max_completion_tokens": 800}
        if stream:
            kwargs.update(stream=True, stream_options={"include_usage": True})
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        try:
            return self.client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            msg = str(exc).lower()
            if "reasoning" in msg and "reasoning_effort" in kwargs:   # el modelo no razona: se omite
                self.reasoning_effort = None
                kwargs.pop("reasoning_effort")
                return self.client.chat.completions.create(**kwargs)
            # TODO EXTRA-2: haz lo mismo cuando el error mencione "temperature":
            #   self.temperature = None, quita "temperature" de kwargs y reintenta.
            if "temperature" in msg and "temperature" in kwargs:   # el modelo no acepta temperature: se omite
                self.temperature = None
                kwargs.pop("temperature")
                return self.client.chat.completions.create(**kwargs)
            raise
