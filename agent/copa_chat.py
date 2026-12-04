"""Chat por consola con el agente de la Copa (RAG + memoria + herramientas + defensa).

Uso:  python -m agent.copa_chat            (thread_id "consola")
      python -m agent.copa_chat --pasos    (muestra cada paso: documentos, herramientas, filtro)
Comandos: /nuevo (otro thread_id)  /costo  /salir
"""
from __future__ import annotations

import json
import sys
import uuid

from agent.config import Settings
from agent.copa import CopaAgent
from agent.llm import make_client


def main() -> int:
    s = Settings.from_env()
    agent = CopaAgent(make_client(s), s)
    if agent.store.count() == 0:
        print("El índice está vacío. Corre primero: python -m rag.ingest")
        return 1
    show = "--pasos" in sys.argv
    thread, total = "consola", 0.0
    print(f"Asistente FUP ({s.team_name}) · {agent.store.count()} chunks indexados · /salir para terminar\n")
    while True:
        try:
            q = input("tú › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q == "/salir":
            return 0
        if q == "/nuevo":
            thread = uuid.uuid4().hex[:8]
            print(f"(nueva conversación: {thread})\n")
            continue
        if q == "/costo":
            print(f"(costo acumulado: US$ {total:.6f})\n")
            continue
        t = agent.answer(thread, q)
        total += t.cost_usd
        print(f"agente › {t.answer}")
        for src in t.sources:
            print(f"   [{src['n']}] {src['source']} (score {src['score']})")
        print(f"   {t.usage['prompt_tokens']}+{t.usage['completion_tokens']} tokens · "
              f"US$ {t.cost_usd:.6f} · {t.latency_ms} ms")
        if show:
            for st in t.steps:
                print("   · " + json.dumps(st, ensure_ascii=False))
        print()


if __name__ == "__main__":
    sys.exit(main())
