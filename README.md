# Lumen Innovations · Bootcamp AI Agents & Cloud

Proyecto integrador: cada equipo construye **un** asistente institucional que crece sesión a sesión hasta quedar desplegado en Azure.

## Arranque en 6 pasos

```bash
git clone <url-que-te-da-el-instructor> lumen-agent && cd lumen-agent
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                  # Windows: copy .env.example .env  → y llénalo
python check_setup.py                 # debe terminar en TODO EN VERDE
```

¿Python o Git rotos en tu máquina? Abre el repo en **GitHub Codespaces** (botón *Code → Codespaces*): trae todo instalado.

## Qué hay en cada carpeta

| Carpeta | Para qué | Sesión |
|---|---|---|
| `agent/` | el agente: cliente LLM, system prompt, memoria | 1, 5 |
| `app/` | API FastAPI que se despliega | 3 |
| `rag/` | embeddings, chunking y base vectorial | 2, 3, 7 |
| `tools/` | herramientas que el agente puede llamar | 4 |
| `eval/` | evaluación y red-team | 6 |
| `infra/` | scripts de despliegue en Azure | 3, 7, 8 |
| `docs/` | guías de cada lab | todas |

## Ramas de checkpoint

Si te atrasas, salta al punto de partida de la sesión:

```bash
git fetch && git switch s3-start     # ejemplo: arrancar la Sesión 3 desde cero
```

`sN-start` = el código con el que arranca la sesión N · `sN-end` = la solución de referencia.

## Pruebas

```bash
pytest                    # la plantilla: siempre en verde
pytest tests/lab1         # tu Lab 1: en rojo al empezar, en verde al terminar
```

## Reglas

- **Nunca** subas `.env` a Git.
- Toda llamada al modelo cuesta. Usa `/tokens` en el chat para ver cuánto llevas.
- Guía del Lab 1: [`docs/lab1.md`](docs/lab1.md).
