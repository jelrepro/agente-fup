"""Pruebas de la plantilla: corren en verde en TODAS las ramas de checkpoint."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.config import normalize_endpoint
from tests import fake_azure

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("raw,expected", [
    ("https://r.openai.azure.com", "https://r.openai.azure.com/openai/v1/"),
    ("https://r.openai.azure.com/", "https://r.openai.azure.com/openai/v1/"),
    ("https://r.openai.azure.com/openai", "https://r.openai.azure.com/openai/v1/"),
    ("https://r.openai.azure.com/openai/v1/", "https://r.openai.azure.com/openai/v1/"),
    ("https://proxy.example.io/v1", "https://proxy.example.io/v1/"),
    ("", ""),
])
def test_normalize_endpoint(raw, expected):
    assert normalize_endpoint(raw) == expected


def test_healthz():
    from app.main import app
    r = TestClient(app).get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.fixture(scope="module")
def azure_url():
    return fake_azure.start()


def run_check(tmp_path, env: dict) -> subprocess.CompletedProcess:
    (tmp_path / ".env").write_text("\n".join(f"{k}={v}" for k, v in env.items()))
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("AZURE_", "CHAT_", "EMBEDDINGS_"))}
    clean["PYTHONPATH"] = str(ROOT)
    return subprocess.run([sys.executable, str(ROOT / "check_setup.py")], cwd=tmp_path,
                          capture_output=True, text=True, env=clean, timeout=60)


def base_env(url, **over):
    env = {"AZURE_OPENAI_ENDPOINT": url, "AZURE_OPENAI_API_KEY": "good",
           "CHAT_DEPLOYMENT": "chat", "EMBEDDINGS_DEPLOYMENT": "embeddings"}
    env.update(over)
    return env


def test_check_setup_green(tmp_path, azure_url):
    r = run_check(tmp_path, base_env(azure_url))
    assert r.returncode == 0, r.stdout
    assert "TODO EN VERDE" in r.stdout


def test_check_setup_no_env(tmp_path):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("AZURE_", "CHAT_", "EMBEDDINGS_"))}
    clean["PYTHONPATH"] = str(ROOT)
    r = subprocess.run([sys.executable, str(ROOT / "check_setup.py")], cwd=tmp_path,
                       capture_output=True, text=True, env=clean, timeout=60)
    assert r.returncode == 1 and "cp .env.example .env" in r.stdout


@pytest.mark.parametrize("over,needle", [
    ({"AZURE_OPENAI_API_KEY": "bad"}, "401 llave inválida"),
    ({"CHAT_DEPLOYMENT": "missing"}, "404 no existe el deployment 'missing'"),
    ({"EMBEDDINGS_DEPLOYMENT": "missing"}, "Modelo de embeddings: 404"),
    ({"CHAT_DEPLOYMENT": "throttled"}, "429 sin cuota"),
    ({"AZURE_OPENAI_API_KEY": "pega-aqui-tu-llave"}, "Variables sin llenar"),
])
def test_check_setup_errors_have_fix(tmp_path, azure_url, over, needle):
    r = run_check(tmp_path, base_env(azure_url, **over))
    assert r.returncode == 1
    assert needle in r.stdout and "Solución:" in r.stdout


def test_check_setup_no_temperature_is_warning_only(tmp_path, azure_url):
    r = run_check(tmp_path, base_env(azure_url, CHAT_DEPLOYMENT="notemp"))
    assert r.returncode == 0, r.stdout
    assert "no acepta temperature" in r.stdout


def test_check_setup_unreachable(tmp_path):
    r = run_check(tmp_path, base_env("http://127.0.0.1:1"))
    assert r.returncode == 1 and "no hay conexión" in r.stdout


def test_check_setup_reasoning_rejected_is_warning_only(tmp_path, azure_url):
    r = run_check(tmp_path, base_env(azure_url, CHAT_DEPLOYMENT="noreason", REASONING_EFFORT="minimal"))
    assert r.returncode == 0, r.stdout
    assert "no acepta REASONING_EFFORT" in r.stdout
