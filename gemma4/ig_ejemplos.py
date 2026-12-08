"""Integrated Gradients por palabra para unos pocos comentarios de ejemplo (figura del informe).

    uv run python gemma4/ig_ejemplos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from evaluar_anteproyecto import ADAPTADOR, OUT, palabras  # noqa: E402
from infer_gemma4_sentiment import Gemma4Sentiment  # noqa: E402

EJEMPLOS = [
    "La enfermera de la noche fue un amor, pero el baño de la habitación estaba sucio.",
    "Esperé casi tres horas en la guardia y nadie me explicó nada.",
    "Excelente el trato del cardiólogo, me explicó todo con paciencia.",
]


def main() -> None:
    clf = Gemma4Sentiment(ADAPTADOR)
    out = []
    for t in EJEMPLOS:
        r = clf.integrated_gradients(t, internal_batch_size=2)
        ws = palabras(r["tokens"], r["atribuciones"])
        out.append({"texto": t, "pred": r["pred"], "p": float(clf.predict([t])[0]["probs"][r["pred"]]),
                    "palabras": [(w, float(a)) for w, a, _ in ws], "delta_convergencia": r["delta_convergencia"]})
        print(r["pred"], [(w, round(a, 2)) for w, a, _ in ws])
    C.save_json(out, OUT / "ig_ejemplos.json")


if __name__ == "__main__":
    main()
