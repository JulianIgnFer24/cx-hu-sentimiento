"""Paso 4 · Recortar spans (la parte del comentario que habla de un tema).

1. Partir el texto ORIGINAL en cláusulas: cortes en , . ; : ! ? ¿ ¡ y conectores
   (pero, aunque, además, encima, sin embargo, en cambio, mientras que, porque) y en
   " y " cuando lo que sigue empieza una cláusula nueva (artículo, pronombre o negación).
2. Elegir spans:
   - NEG/POS confiables: puntaje = suma de atribuciones POSITIVAS de las palabras de la
     cláusula; se conservan las que tienen >= fraccion_minima del total del comentario.
   - NEU e inciertos: cláusulas con >= palabras_contenido_min palabras de contenido.
   - Respaldo: si no queda ninguna, el comentario completo es el span.
3. Marcar genéricos: spans cuyas palabras de contenido son todas de sentimiento puro.
"""
from __future__ import annotations

import re

import pandas as pd

from .config import cfg, content_words, sentiment_words

_CONNECTORS = r"pero|aunque|adem[aá]s|encima|sin embargo|en cambio|mientras que|porque"
_Y_NEW_CLAUSE = (r"y(?=\s+(?:el|la|los|las|un|una|me|nos|te|le|les|se|no|nadie|nunca|encima|"
                 r"adem[aá]s|tambi[eé]n|despu[eé]s|lo|mi|mis|su|sus)\b)")
SPLIT_RE = re.compile(rf"[,.;:!?¿¡\n]+|\b(?:y\s+)?(?:{_CONNECTORS})\b|\b{_Y_NEW_CLAUSE}", re.IGNORECASE)
_NUMERIC_PRAISE = re.compile(r"^\d+(?:/\d+)?%?$")


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and not text[s].isalnum():
        s += 1
    while e > s and not text[e - 1].isalnum():
        e -= 1
    return s, e


def clauses(text: str) -> list[tuple[int, int]]:
    """Rangos [ini, fin) de las cláusulas en el texto original (sin bordes vacíos).

    Un corte en " y " solo se mantiene si las dos partes tienen >= 2 palabras de contenido:
    separa "tardaron una hora en traerla | y el mozo nos ignoró" pero no
    "los médicos y las enfermeras fueron excelentes" (enumeración, no cláusula nueva)."""
    pieces, last, by_y = [], 0, []
    for m in SPLIT_RE.finditer(text):
        pieces.append((last, m.start()))
        by_y.append(m.group(0).strip().lower() == "y")  # separador que sigue a esta pieza
        last = m.end()
    pieces.append((last, len(text)))
    by_y.append(False)
    merged: list[list[int]] = []  # [ini, fin, termina_en_y]
    for (s, e), y in zip(pieces, by_y):
        if merged and merged[-1][2]:
            ps, pe, _ = merged[-1]
            if len(content_words(text[ps:pe])) < 2 or len(content_words(text[s:e])) < 2:
                merged[-1] = [ps, e, y]  # se deshace el corte en "y"
                continue
        merged.append([s, e, y])
    res = []
    for s, e, _ in merged:
        s, e = _trim(text, s, e)
        if e > s:
            res.append((s, e))
    return res


def is_generic(span: str) -> bool:
    words = content_words(span)
    sw = sentiment_words()
    return all(w in sw or _NUMERIC_PRAISE.match(w) for w in words)


def spans_for_comment(row: pd.Series, attrs: pd.DataFrame | None) -> list[dict]:
    c = cfg()["spans"]
    text = row["texto"]
    cl = clauses(text)
    chosen: list[tuple[int, int, float | None]] = []
    if row["grupo"] in ("NEG_confiable", "POS_confiable") and attrs is not None and len(attrs):
        pos_attr = attrs["atribucion"].clip(lower=0)
        total = pos_attr.sum()
        for s, e in cl:
            inside = (attrs["ini_orig"] >= s) & (attrs["ini_orig"] < e)
            score = float(pos_attr[inside].sum() / total) if total > 0 else 0.0
            if score >= c["fraccion_minima"]:
                chosen.append((s, e, score))
    else:
        for s, e in cl:
            if len(content_words(text[s:e])) >= c["palabras_contenido_min"]:
                chosen.append((s, e, None))
    respaldo = not chosen
    if respaldo:
        chosen = [(0, len(text), 1.0 if row["grupo"] in ("NEG_confiable", "POS_confiable") else None)]
    out = []
    for k, (s, e, score) in enumerate(chosen):
        span = text[s:e].strip()
        out.append({"span_id": f"{row['id']}_{k}", "id_comentario": row["id"], "span": span,
                    "ini": s, "fin": e, "score": score, "polaridad": row["polaridad"],
                    "grupo": row["grupo"], "incierto": bool(row["incierto"]),
                    "respaldo": respaldo, "generico": is_generic(span)})
    return out


def run(df: pd.DataFrame, atribuciones: pd.DataFrame) -> pd.DataFrame:
    by_id = {k: g for k, g in atribuciones.groupby("id")} if len(atribuciones) else {}
    rows = []
    for _, r in df.iterrows():
        rows.extend(spans_for_comment(r, by_id.get(r["id"])))
    return pd.DataFrame(rows)
