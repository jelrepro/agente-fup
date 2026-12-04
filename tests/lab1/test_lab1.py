"""Pruebas del Lab 1. En s1-start fallan a propósito; tu trabajo es ponerlas en verde.

    pytest tests/lab1 -k base     # nivel BASE
    pytest tests/lab1 -k reto     # nivel RETO
    pytest tests/lab1 -k extra    # nivel EXTRA
"""
from __future__ import annotations

import pytest

from agent.agent import Agent, load_system_prompt
from agent.config import Settings
from agent.llm import make_client
from tests import fake_azure


@pytest.fixture(scope="module")
def client():
    url = fake_azure.start()
    return make_client(Settings(endpoint=url + "/openai/v1/", api_key="good", chat_deployment="chat",
                                embeddings_deployment="embeddings", team_name="test"))


def make(client, **kw) -> Agent:
    return Agent(client=client, deployment=kw.pop("deployment", "chat"), system_prompt="Eres útil.", **kw)


def test_base_system_prompt_loads():
    assert "asistente" in load_system_prompt().lower()


def test_base_ask_returns_text(client):
    assert make(client).ask("hola").startswith("eco[1]: hola")


def test_base_remembers_conversation(client):
    a = make(client)
    a.ask("me llamo Ana")
    assert a.ask("¿cómo me llamo?").startswith("eco[2]")
    assert a.messages()[0]["role"] == "system"
    assert [m["role"] for m in a.history] == ["user", "assistant", "user", "assistant"]


def test_reto_counts_tokens(client):
    a = make(client)
    a.ask("uno")
    a.ask("dos")
    assert a.last_usage.total > 0
    assert a.total_usage.total > a.last_usage.total


def test_reto_trims_history(client):
    a = make(client, max_turns=2)
    for i in range(5):
        a.ask(f"mensaje {i}")
    assert len(a.history) == 4
    assert a.history[0]["content"] == "mensaje 3"


def test_extra_streaming(client):
    a = make(client)
    pieces = list(a.ask_stream("hola en streaming"))
    assert len(pieces) > 1
    assert "".join(pieces).startswith("eco[1]")
    assert a.history[-1]["role"] == "assistant" and a.last_usage.total > 0


def test_extra_skips_temperature_when_unsupported(client):
    a = make(client, deployment="notemp", temperature=0.9)
    assert a.ask("hola").startswith("eco")
    assert a.temperature is None


def test_base_skips_reasoning_when_model_does_not_reason(client):
    # ya viene resuelto en s1-start: sirve de ejemplo para EXTRA-2
    a = make(client, deployment="noreason", reasoning_effort="minimal", temperature=None)
    assert a.ask("hola").startswith("eco")
    assert a.reasoning_effort is None
