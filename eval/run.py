"""Evaluación con las 15 preguntas fijas (S6). Medir antes y después de cada cambio.

  python -m eval.run                          # completo: busca, responde, mide y escribe eval/reporte.md
  python -m eval.run --solo-busqueda          # solo hit@k (barato: solo embeddings)
  python -m eval.run --store chroma --etiqueta chroma
  python -m eval.run --comparar               # tabla con todas las corridas → eval/comparacion.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eval.metricas import abstencion_correcta, cita_valida, hit_at_k

HERE = Path(__file__).resolve().parent
OUT = HERE / "resultados"


def pct(xs: list[bool]) -> float:
    return round(100 * sum(xs) / len(xs), 1) if xs else 0.0


def run(etiqueta: str, store_kind: str | None, solo_busqueda: bool) -> dict:
    from agent.config import Settings
    from agent.copa import CopaAgent
    from agent.llm import make_client
    from agent.obs import percentil
    from rag.store import make_store

    s = Settings.from_env()
    agent = CopaAgent(make_client(s), s, store=make_store(store_kind))
    preguntas = json.loads((HERE / "preguntas.json").read_text(encoding="utf-8"))
    filas = []
    for p in preguntas:
        t0 = time.perf_counter()
        hits, _ = agent.retrieve(p["pregunta"])
        ms_busqueda = (time.perf_counter() - t0) * 1000
        fila = {"id": p["id"], "pregunta": p["pregunta"], "esperada": p["fuente"],
                "recuperadas": [c.source for c, _ in hits],
                "top_score": round(hits[0][1], 3) if hits else None, "ms_busqueda": round(ms_busqueda)}
        fila["hit"] = hit_at_k(p["fuente"], fila["recuperadas"])
        if not solo_busqueda:
            t = agent.answer(f"eval-{p['id']}", p["pregunta"])
            fila.update(respuesta=t.answer, costo_usd=t.cost_usd, ms=t.latency_ms,
                        cita=cita_valida(t.answer, len(hits)) if p["fuente"] else None,
                        abstencion=abstencion_correcta(p["fuente"], t.answer))
        filas.append(fila)
        ok = fila["hit"] if p["fuente"] else (not fila["recuperadas"] if solo_busqueda else fila["abstencion"])
        print(f"{p['id']:>2} {'OK   ' if ok else 'FALLA'} {p['pregunta']}")

    con = [f for f in filas if f["esperada"]]
    r = {"etiqueta": etiqueta, "fecha": time.strftime("%Y-%m-%d %H:%M"), "store": type(agent.store).__name__,
         "chunks": agent.store.count(), "k": agent.k, "min_score": agent.min_score,
         "hit_at_k": pct([f["hit"] for f in con]),
         "ms_busqueda_p50": percentil([f["ms_busqueda"] for f in filas], 50)}
    if not solo_busqueda:
        r.update(citas=pct([f["cita"] for f in con]), abstencion=pct([f["abstencion"] for f in filas]),
                 costo_p50_usd=percentil([f["costo_usd"] for f in filas], 50),
                 costo_total_usd=round(sum(f["costo_usd"] for f in filas), 6),
                 ms_p95=percentil([f["ms"] for f in filas], 95))
    OUT.mkdir(exist_ok=True)
    (OUT / f"{time.strftime('%Y%m%d-%H%M')}_{etiqueta}.json").write_text(
        json.dumps({"resumen": r, "filas": filas}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not solo_busqueda:
        escribir_reporte(r, filas)
    linea = f"{s.team_name} [{etiqueta}]: hit@{agent.k} {r['hit_at_k']}%"
    if not solo_busqueda:
        linea += (f" · citas {r['citas']}% · abstención {r['abstencion']}% · costo p50 US$ {r['costo_p50_usd']}"
                  f" · ms p95 {r['ms_p95']}")
    print(linea + ("" if solo_busqueda else "  (detalle: eval/reporte.md)"))
    return r


def escribir_reporte(r: dict, filas: list[dict]) -> None:
    def marca(v):
        return "—" if v is None else ("sí" if v else "no")
    lineas = [f"# Reporte de evaluación · {r['etiqueta']} · {r['fecha']}", "",
              f"Base: {r['store']} · {r['chunks']} chunks · k={r['k']} · MIN_SCORE={r['min_score']}", "",
              "| Métrica | Valor |", "|---|---|",
              f"| hit@{r['k']} (búsqueda) | {r['hit_at_k']} % |", f"| Citas válidas (generación) | {r['citas']} % |",
              f"| Abstención correcta (honestidad) | {r['abstencion']} % |",
              f"| Costo p50 por pregunta | US$ {r['costo_p50_usd']} |", f"| Costo de las 15 | US$ {r['costo_total_usd']} |",
              f"| Latencia p95 | {r['ms_p95']} ms |", "",
              "| # | Pregunta | Esperada | Hit | Cita | Abst. | Score | Respuesta |", "|---|---|---|---|---|---|---|---|"]
    for f in filas:
        resp = (f.get("respuesta") or "").replace("\n", " ").replace("|", "/")[:140]
        lineas.append(f"| {f['id']} | {f['pregunta']} | {f['esperada'] or '(fuera del corpus)'} | {marca(f['hit'])} | "
                      f"{marca(f['cita'])} | {marca(f['abstencion'])} | {f['top_score']} | {resp} |")
    (HERE / "reporte.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def comparar() -> None:
    cols = ["etiqueta", "fecha", "store", "chunks", "min_score", "hit_at_k", "citas", "abstencion",
            "costo_p50_usd", "ms_busqueda_p50", "ms_p95"]
    filas = [json.loads(f.read_text(encoding="utf-8"))["resumen"] for f in sorted(OUT.glob("*.json"))]
    md = ["# Comparación de corridas", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r.get(c, "—")) for c in cols) + " |" for r in filas]
    md += ["", "**Decisión:** _(escribe aquí una línea con el número que la justifica)_"]
    (HERE / "comparacion.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiqueta", default="base")
    ap.add_argument("--store", choices=["json", "chroma"], default=None)
    ap.add_argument("--solo-busqueda", action="store_true")
    ap.add_argument("--comparar", action="store_true")
    a = ap.parse_args()
    comparar() if a.comparar else run(a.etiqueta, a.store, a.solo_busqueda)
