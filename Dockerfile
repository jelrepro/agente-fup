# Imagen base del agente. Se usa desde la Sesión 3 (primer deploy) y se endurece en la Sesión 8.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent ./agent
COPY app ./app
COPY rag ./rag
COPY tools ./tools
COPY data ./data

EXPOSE 8000
RUN useradd --create-home agente && chown -R agente /srv
USER agente
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
