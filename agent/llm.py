"""Fábrica del cliente LLM.

Usamos la API v1 de Azure OpenAI con el cliente estándar `OpenAI`: no hay
`api-version` que configurar. El mismo código sirve contra el proxy del
instructor porque también habla el protocolo OpenAI.
"""
from __future__ import annotations

from openai import OpenAI

from agent.config import Settings


def make_client(settings: Settings | None = None) -> OpenAI:
    s = settings or Settings.from_env()
    return OpenAI(base_url=s.endpoint, api_key=s.api_key, max_retries=2, timeout=30)
