"""Paso 9 · Validación (una vez, antes de dar los resultados por buenos).

1. Deletion test (NEG y POS por separado): borrar las k palabras con mayor atribución y medir
   cuánto baja la diferencia de logits objetivo, contra borrar k palabras al azar.
2. Comparación con SHAP (Partition explainer, masker de texto) en hasta N comentarios por
   polaridad: coincidencia del top de palabras con IG.
3. Revisión de atajos: palabras con mucha atribución que no deberían ser motivo
   (marcadores @usuario/url/emoji, números, signos, descripciones de emojis).
4. Revisión de temas: 20 comentarios al azar con sus temas, y comparación con los temas de
   referencia del dataset sintético (pureza, NMI, acierto).
5. (Extra) Sentimiento en el dominio: predicción del modelo vs. polaridad de referencia.
"""
from __future__ import annotations

import random
import re

import numpy as np
import pandas as pd
import torch

from .clasificar import load_sentiment_model
from .config import cfg, strip_accents

_NORM = re.compile(r"[^\wáéíóúñü@]")


def _norm(w: str) -> str:
    return strip_accents(_NORM.sub("", w.lower()))


@torch.no_grad()
def logit_diff(texts: list[str], target: str) -> np.ndarray:
    tok, model, labels = load_sentiment_model()
    a, b = (labels["NEG"], labels["POS"]) if target == "NEG-POS" else (labels["POS"], labels["NEG"])
    out = []
    for i in range(0, len(texts), 64):
        enc = tok([str(t) for t in texts[i:i + 64]], truncation=True, max_length=128, padding=True,
                  return_tensors="pt").to(model.device)
        lo = model(**enc).logits.float()
        out.append((lo[:, a] - lo[:, b]).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def _delete(text: str, spans: list[tuple[int, int]]) -> str:
    for s, e in sorted(spans, reverse=True):
        text = text[:s] + text[e:]
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- 1. deletion
def deletion_test(cl: pd.DataFrame, attrs: pd.DataFrame) -> dict:
    v = cfg()["validacion"]
    rng = random.Random(v["seed"])
    k = v["deletion_k"]
    texts = cl.set_index("id")["texto_pre"]
    res = {}
    for target in ("NEG-POS", "POS-NEG"):
        a = attrs[attrs["target"] == target]
        ids = sorted(a["id"].unique())
        ids = rng.sample(ids, min(v["deletion_muestra"], len(ids)))
        orig, top, rand = [], [], []
        for cid in ids:
            w = a[a["id"] == cid]
            if len(w) <= k:
                continue
            t = texts[cid]
            spans = list(zip(w["ini_pre"], w["fin_pre"]))
            order = np.argsort(-w["atribucion"].to_numpy())
            orig.append(t)
            top.append(_delete(t, [spans[i] for i in order[:k]]))
            rand.append([_delete(t, rng.sample(spans, k)) for _ in range(v["deletion_aleatorias"])])
        f0 = logit_diff(orig, target)
        ft = logit_diff(top, target)
        fr = logit_diff([x for r in rand for x in r], target).reshape(len(orig), -1).mean(1)
        drop_top, drop_rand = f0 - ft, f0 - fr
        res[target] = {"n": len(orig), "k": k, "caida_media_top": float(drop_top.mean()),
                       "caida_media_azar": float(drop_rand.mean()),
                       "pct_top_mayor_que_azar": float((drop_top > drop_rand).mean()),
                       "f_media_original": float(f0.mean())}
    return res


# --------------------------------------------------------------------------- 2. SHAP
def _shap_words(sv) -> list[tuple[str, float]]:
    words: list[list] = []
    for tok, val in zip(sv.data, sv.values):
        if tok == "":
            continue
        if not words or tok.startswith(" "):
            words.append([tok.strip(), float(val)])
        else:
            words[-1][0] += tok
            words[-1][1] += float(val)
    return [(w, v) for w, v in words if w]


def shap_comparison(cl: pd.DataFrame, attrs: pd.DataFrame, top: int = 3) -> dict:
    import shap

    v = cfg()["validacion"]
    rng = random.Random(v["seed"])
    tok, _, _ = load_sentiment_model()
    texts = cl.set_index("id")["texto_pre"]
    res = {}
    for target in ("NEG-POS", "POS-NEG"):
        a = attrs[attrs["target"] == target]
        ids = sorted(a["id"].unique())
        ids = rng.sample(ids, min(v["shap_muestra"], len(ids)))
        explainer = shap.Explainer(lambda x, t=target: logit_diff(list(x), t), shap.maskers.Text(tok))
        overlaps, top1 = [], []
        for cid in ids:
            sv = explainer([texts[cid]])[0]
            s_words = sorted(_shap_words(sv), key=lambda x: -x[1])
            s_top = [_norm(w) for w, _ in s_words[:top]]
            w = a[a["id"] == cid].sort_values("atribucion", ascending=False)
            i_top = [_norm(x) for x in w["palabra"].head(top)]
            overlaps.append(len(set(s_top) & set(i_top)) / top)
            top1.append(bool(s_top) and bool(i_top) and s_top[0] == i_top[0])
        res[target] = {"n": len(ids), "top": top, "coincidencia_media_topk": float(np.mean(overlaps)),
                       "pct_top1_igual": float(np.mean(top1))}
    return res


# --------------------------------------------------------------------------- 3. atajos
_MARKERS = {"@usuario", "usuario", "url", "hashtag", "emoji"}


def shortcut_review(attrs: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    a = attrs.copy()
    a["w"] = a["palabra"].map(lambda w: w.lower())
    rows = []
    for target, g in a.groupby("target"):
        r = (g.groupby("w")["atribucion"].agg(["mean", "count"]).query("count >= 3")
             .sort_values("mean", ascending=False).head(n).reset_index())
        for _, x in r.iterrows():
            w = x["w"]
            flag = ("marcador del preprocesamiento" if _norm(w) in _MARKERS or w in _MARKERS
                    else "número" if re.fullmatch(r"[\d/%.,]+", w)
                    else "signos" if not re.search(r"\w", w) else "")
            rows.append({"target": target, "palabra": w, "atribucion_media": x["mean"],
                         "frecuencia": int(x["count"]), "posible_atajo": flag})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 4. temas
def topic_review(largo: pd.DataFrame, ref: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Compara los temas asignados con los de referencia (dataset sintético)."""
    from sklearn.metrics import normalized_mutual_info_score

    v = cfg()["validacion"]
    ref = ref.set_index("id")["temas_ref"].str.split("|")
    lg = largo[~largo["nombre_tema"].isin(["Sin tema"])]
    # Mapeo tema descubierto -> tema de referencia mayoritario (sobre comentarios de un solo tema)
    one = lg[lg["id_comentario"].map(ref.str.len()) == 1].copy()
    one["ref"] = one["id_comentario"].map(ref.str[0])
    mapping = one.groupby("nombre_tema")["ref"].agg(lambda s: s.value_counts().index[0]).to_dict()
    purity = float(one.groupby("nombre_tema")["ref"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(one))
    nmi = float(normalized_mutual_info_score(one["ref"], one["nombre_tema"]))
    por_com = largo.groupby("id_comentario")["nombre_tema"].apply(list)
    acierto = []
    for cid, temas in por_com.items():
        mapped = {mapping.get(t) for t in temas if t in mapping}
        acierto.append(bool(mapped & set(ref[cid])))
    rng = random.Random(v["seed"])
    sample_ids = rng.sample(sorted(por_com.index), v["revision_temas_muestra"])
    texts = largo.drop_duplicates("id_comentario").set_index("id_comentario")
    rows = [{"id": cid, "texto": texts.loc[cid, "texto"], "polaridad": texts.loc[cid, "polaridad"],
             "temas_asignados": " / ".join(por_com[cid]), "temas_referencia": " / ".join(ref[cid]),
             "coincide_auto": bool({mapping.get(t) for t in por_com[cid]} & set(ref[cid])),
             "correcto_revision_humana": ""} for cid in sample_ids]
    stats = {"pureza": purity, "nmi": nmi, "pct_comentarios_con_algun_tema_correcto": float(np.mean(acierto)),
             "pct_muestra_correcta_auto": float(np.mean([r["coincide_auto"] for r in rows])),
             "mapeo_tema_a_referencia": mapping}
    return stats, pd.DataFrame(rows)


# --------------------------------------------------------------------------- 5. sentimiento
def sentiment_vs_ref(cl: pd.DataFrame, ref: pd.DataFrame) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    m = cl.merge(ref[["id", "polaridad_ref"]], on="id")
    m = m[m["polaridad_ref"] != "mix"]
    y = m["polaridad_ref"].map({"neg": "NEG", "neu": "NEU", "pos": "POS"})
    labels = ["NEG", "NEU", "POS"]
    return {"n": len(m), "accuracy": float(accuracy_score(y, m["pred"])),
            "f1_macro": float(f1_score(y, m["pred"], average="macro")),
            "recall_neg": float((m["pred"][y == "NEG"] == "NEG").mean()),
            "matriz_confusion": confusion_matrix(y, m["pred"], labels=labels).tolist(), "etiquetas": labels}


# --------------------------------------------------------------------------- informe
def _pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def write_report(out: dict, atajos: pd.DataFrame, muestra: pd.DataFrame | None, file) -> None:
    c = out["convergencia_ig"]
    L = ["# Validación · Etapa 2 (temas por polaridad)", "",
         "Generado automáticamente por `scripts/etapa2/pipeline.py --desde 9`. Datos: comentarios "
         "**sintéticos** (ver `datasets/sinteticos/`); los números no describen comentarios reales.", "",
         "## 0. Convergencia de Integrated Gradients",
         f"- {c['n']} comentarios explicados (NEG y POS confiables); convergieron **{_pct(c['pct_convergio'])}**.",
         f"- Pasos usados: {c['pasos']}. |delta| / |f(x) − f(baseline)|: mediana {c['ratio_delta_mediana']:.3f}, "
         f"máximo {c['ratio_delta_max']:.3f} (tolerancia {cfg()['ig']['tolerancia_delta']}).", "",
         "## 1. Deletion test", "",
         "Borrar las k palabras con mayor atribución debería bajar la diferencia de logits objetivo "
         "más que borrar k palabras al azar.", "",
         "| Objetivo | n | k | Caída media (top-k) | Caída media (azar) | % comentarios con caída top-k > azar |",
         "|---|---|---|---|---|---|"]
    for t, d in out["deletion"].items():
        L.append(f"| {t} | {d['n']} | {d['k']} | {d['caida_media_top']:.2f} | {d['caida_media_azar']:.2f} | "
                 f"{_pct(d['pct_top_mayor_que_azar'])} |")
    L += ["", "## 2. Comparación con SHAP", "",
          "| Objetivo | n | Coincidencia media del top-3 (IG vs SHAP) | % con la misma palabra top-1 |",
          "|---|---|---|---|"]
    for t, d in out["shap"].items():
        L.append(f"| {t} | {d['n']} | {_pct(d['coincidencia_media_topk'])} | {_pct(d['pct_top1_igual'])} |")
    L += ["", "## 3. Revisión de atajos", "",
          "Palabras con mayor atribución media (frecuencia ≥ 3). La columna `posible_atajo` marca "
          "automáticamente marcadores del preprocesamiento, números y signos; el resto requiere lectura "
          "humana. Tabla completa: `validacion_atajos.csv`.", "",
          "| Objetivo | Palabra | Atribución media | Frecuencia | Posible atajo |", "|---|---|---|---|---|"]
    for _, r in atajos.groupby("target").head(10).iterrows():
        L.append(f"| {r['target']} | {r['palabra']} | {r['atribucion_media']:.2f} | {r['frecuencia']} | "
                 f"{r['posible_atajo'] or '—'} |")
    if "temas" in out:
        t = out["temas"]
        L += ["", "## 4. Revisión de temas", "",
              "Comparación con los temas de referencia del dataset sintético (puestos por quien redactó "
              "los comentarios). Cada tema descubierto se mapea al tema de referencia mayoritario.", "",
              f"- Pureza: **{t['pureza']:.2f}** · NMI: **{t['nmi']:.2f}** (sobre comentarios de un solo tema).",
              f"- Comentarios con al menos un tema correcto: **{_pct(t['pct_comentarios_con_algun_tema_correcto'])}**.",
              f"- Muestra de {len(muestra)} comentarios al azar, acierto automático: "
              f"**{_pct(t['pct_muestra_correcta_auto'])}**. La columna de revisión humana queda para completar "
              "en `validacion_muestra_temas.csv`.", "",
              "| Texto | Temas asignados | Temas de referencia | ¿Coincide? |", "|---|---|---|---|"]
        for _, r in muestra.iterrows():
            L.append(f"| {r['texto']} | {r['temas_asignados']} | {r['temas_referencia']} | "
                     f"{'sí' if r['coincide_auto'] else 'no'} |")
        L += ["", "Mapeo tema descubierto → referencia: " +
              "; ".join(f"{k} → {v}" for k, v in t["mapeo_tema_a_referencia"].items())]
    if "sentimiento_vs_referencia" in out:
        s = out["sentimiento_vs_referencia"]
        L += ["", "## 5. (Extra) Sentimiento en comentarios de hospital", "",
              f"Modelo de sentimiento de la etapa 1 sobre {s['n']} comentarios sintéticos (sin los mixtos): "
              f"accuracy **{s['accuracy']:.3f}**, F1 macro **{s['f1_macro']:.3f}**, recall NEG **{s['recall_neg']:.3f}**.", "",
              "| real \\ predicción | NEG | NEU | POS |", "|---|---|---|---|"]
        for lab, row in zip(s["etiquetas"], s["matriz_confusion"]):
            L.append(f"| {lab} | " + " | ".join(str(x) for x in row) + " |")
        L += ["", "Ojo: los comentarios sintéticos son más claros que los reales; este número es optimista."]
    L += ["", "## Advertencia", "",
          "Los resultados reflejan lo que aprendió el modelo, no 'la realidad'. Los posibles atajos se "
          "reportan arriba y deben revisarse con datos reales del Hospital."]
    file.write_text("\n".join(L) + "\n", encoding="utf-8")
