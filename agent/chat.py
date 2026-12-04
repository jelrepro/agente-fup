"""Chat por consola con tu agente.  Uso:  python -m agent.chat

Comandos: /tokens  /temp 0.9  /reset  /salir
"""
from __future__ import annotations

import sys

from agent.agent import Agent, load_system_prompt
from agent.config import Settings
from agent.llm import make_client


def main() -> int:
    s = Settings.from_env()
    agent = Agent(client=make_client(s), deployment=s.chat_deployment, system_prompt=load_system_prompt(),
                  reasoning_effort=s.reasoning_effort)
    stream = "--stream" in sys.argv
    print(f"Agente de {s.team_name} listo. Escribe /salir para terminar.\n")
    while True:
        try:
            text = input("tú › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text == "/salir":
            return 0
        if text == "/reset":
            agent.reset()
            print("(memoria borrada)\n")
            continue
        if text == "/tokens":
            u = agent.total_usage
            print(f"(acumulado: {u.prompt_tokens} entrada + {u.completion_tokens} salida = {u.total})\n")
            continue
        if text.startswith("/temp"):
            try:
                agent.temperature = float(text.split()[1])
                print(f"(temperature = {agent.temperature})\n")
            except (IndexError, ValueError):
                print("(uso: /temp 0.7)\n")
            continue
        print("agente › ", end="", flush=True)
        if stream:
            for piece in agent.ask_stream(text):
                print(piece, end="", flush=True)
            print()
        else:
            print(agent.ask(text))
        u = agent.last_usage
        print(f"   [{u.prompt_tokens} + {u.completion_tokens} tokens]\n")


if __name__ == "__main__":
    sys.exit(main())
