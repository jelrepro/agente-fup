"""Configuración única del agente: todo sale de variables de entorno (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))  # el .env de la carpeta donde corres el comando


def normalize_endpoint(raw: str) -> str:
    """Acepta el endpoint 'pelado' del recurso o el v1 y devuelve siempre .../openai/v1/.

    El proxy del instructor ya termina en /v1/ y se respeta tal cual.
    """
    url = (raw or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/openai/v1") or url.endswith("/v1"):
        return url + "/"
    if url.endswith("/openai"):
        return url + "/v1/"
    return url + "/openai/v1/"


@dataclass(frozen=True)
class Settings:
    endpoint: str
    api_key: str
    chat_deployment: str
    embeddings_deployment: str
    team_name: str
    reasoning_effort: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            endpoint=normalize_endpoint(os.getenv("AZURE_OPENAI_ENDPOINT", "")),
            api_key=os.getenv("AZURE_OPENAI_API_KEY", "").strip(),
            chat_deployment=os.getenv("CHAT_DEPLOYMENT", "chat").strip(),
            embeddings_deployment=os.getenv("EMBEDDINGS_DEPLOYMENT", "embeddings").strip(),
            team_name=os.getenv("TEAM_NAME", "equipo-sin-nombre").strip(),
            reasoning_effort=os.getenv("REASONING_EFFORT", "").strip() or None,
        )
