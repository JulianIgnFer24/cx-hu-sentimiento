"""Etapa 2 · Temas en comentarios positivos, negativos y neutros (Pasos 1 a 9).

Uso:
    uv run python scripts/etapa2/pipeline.py               # todos los pasos
    uv run python scripts/etapa2/pipeline.py --desde 6     # retomar desde un paso
    uv run python scripts/etapa2/pipeline.py --hasta 6     # solo hasta descubrir temas
Intermedios en data/etapa2/; entregables en results/etapa2/. Umbrales: configs/temas.yaml.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from cxhu.temas import atribucion, clasificar, grupos, spans
from cxhu.temas.config import cfg, path
from cxhu.utils import ROOT


def paso1():
    df = pd.read_csv(ROOT / cfg()["entrada"]["comentarios"], dtype={"id": str})
    out = clasificar.run(df)
    out.to_parquet(path("datos") / "clasificados.parquet", index=False)
    print(f"Paso 1 · {len(out)} comentarios clasificados: {out['pred'].value_counts().to_dict()}")


def paso2():
    f = path("datos") / "clasificados.parquet"
    df = grupos.assign(pd.read_parquet(f))
    df.to_parquet(f, index=False)
    s = grupos.summary(df)
    (path("resultados") / "grupos_resumen.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print(f"Paso 2 · grupos: {s['por_grupo']}")


def paso3():
    df = pd.read_parquet(path("datos") / "clasificados.parquet")
    attrs, conv = atribucion.run(df)
    attrs.to_parquet(path("datos") / "atribuciones.parquet", index=False)
    conv.to_csv(path("datos") / "convergencia.csv", index=False)
    conv.to_csv(path("resultados") / "convergencia.csv", index=False)
    print(f"Paso 3 · IG en {len(conv)} comentarios · convergieron {conv['convergio'].mean():.0%} · "
          f"pasos usados {conv['n_steps'].value_counts().to_dict()}")


def paso4():
    df = pd.read_parquet(path("datos") / "clasificados.parquet")
    attrs = pd.read_parquet(path("datos") / "atribuciones.parquet")
    sp = spans.run(df, attrs)
    sp.to_parquet(path("datos") / "spans.parquet", index=False)
    print(f"Paso 4 · {len(sp)} spans de {sp['id_comentario'].nunique()} comentarios · genéricos "
          f"{sp['generico'].sum()} · respaldo (comentario completo) {sp.groupby('id_comentario')['respaldo'].first().sum()}")


def paso5():
    from cxhu.temas import embeddings

    sp = pd.read_parquet(path("datos") / "spans.parquet")
    ng = sp[~sp["generico"]]
    emb = embeddings.encode(ng["span"].tolist())
    np.save(path("datos") / "embeddings_crudos.npy", emb)
    if cfg()["embeddings"]["quitar_polaridad"]:
        basis = embeddings.polarity_basis(emb, ng["polaridad"].to_numpy())
        np.save(embeddings.basis_file(), basis)
        emb = embeddings.remove_polarity(emb, basis)
    np.save(path("datos") / "embeddings.npy", emb)
    ng[["span_id"]].to_parquet(path("datos") / "embeddings_index.parquet", index=False)
    print(f"Paso 5 · embeddings {emb.shape} (spans no genéricos) · polaridad proyectada: "
          f"{cfg()['embeddings']['quitar_polaridad']}")


def paso6():
    from cxhu.temas import modelo_temas

    sp = pd.read_parquet(path("datos") / "spans.parquet")
    idx = pd.read_parquet(path("datos") / "embeddings_index.parquet")
    emb = np.load(path("datos") / "embeddings.npy")
    ng = sp.set_index("span_id").loc[idx["span_id"]].reset_index()
    model, t0, t1 = modelo_temas.fit(ng, emb)
    modelo_temas.save(model)
    sp["tema"] = pd.NA
    sp = sp.set_index("span_id")
    sp.loc[ng["span_id"], "tema"] = t1
    sp.loc[ng["span_id"], "tema_inicial"] = t0
    sp.reset_index().to_parquet(path("datos") / "spans.parquet", index=False)
    info = model.get_topic_info()
    info.to_csv(path("resultados") / "bertopic_topic_info.csv", index=False)
    tpc = model.topics_per_class(ng["span"].tolist(), classes=ng["polaridad"].tolist())
    tpc.to_csv(path("resultados") / "bertopic_topics_per_class.csv", index=False)
    n_out0, n_out1 = sum(t == -1 for t in t0), sum(t == -1 for t in t1)
    print(f"Paso 6 · {info.shape[0] - (1 if -1 in info.Topic.values else 0)} temas · outliers "
          f"{n_out0} → {n_out1} tras reduce_outliers")
    for _, r in info.iterrows():
        print(f"  tema {r.Topic:>2} ({r.Count:>3} spans): {', '.join(w for w, _ in model.get_topic(r.Topic)[:6])}")


def _labeled():
    from cxhu.temas import tabla

    sp = pd.read_parquet(path("datos") / "spans.parquet")
    cl = pd.read_parquet(path("datos") / "clasificados.parquet")
    return cl, tabla.label_spans(sp, tabla.topic_names())


def paso7():
    from cxhu.temas import medir, modelo_temas, ranking, tabla

    cl, lab = _labeled()
    largo, _ = tabla.build(cl, lab)
    model = modelo_temas.load()
    kw = {str(t): ", ".join(w for w, _ in model.get_topic(t)[:8]) for t in model.get_topics() if t != -1}
    temas = medir.topic_table(largo, cl, kw)
    temas.to_csv(path("resultados") / "temas.csv", index=False)
    medir.bar_chart(temas, path("resultados") / "temas_por_polaridad.png")
    attrs = pd.read_parquet(path("datos") / "atribuciones.parquet")
    for target, name in (("NEG-POS", "neg"), ("POS-NEG", "pos")):
        ranking.build(attrs, target).to_csv(path("resultados") / f"ranking_palabras_{name}.csv", index=False)
    print(f"Paso 7 · {len(temas)} temas (incluye genéricos y 'Sin tema') · temas.csv, gráfico y rankings")
    show = temas[["nombre", "n_comentarios", "pct_neg", "pct_pos", "pct_neu", "balance", "lectura"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


def paso8():
    from cxhu.temas import tabla

    cl, lab = _labeled()
    largo, ancho = tabla.build(cl, lab)
    largo.to_parquet(path("resultados") / "comentario_temas.parquet", index=False)
    ancho.to_parquet(path("resultados") / "comentarios.parquet", index=False)
    ancho.assign(temas=ancho["temas"].str.join(" | ")).to_csv(path("resultados") / "comentarios.csv", index=False)
    print(f"Paso 8 · {len(largo)} pares comentario–tema · {len(ancho)} comentarios · "
          f"temas por comentario (media) {ancho['temas'].str.len().mean():.2f}")


def paso9():
    from cxhu.temas import validacion as val

    cl = pd.read_parquet(path("datos") / "clasificados.parquet")
    attrs = pd.read_parquet(path("datos") / "atribuciones.parquet")
    conv = pd.read_csv(path("datos") / "convergencia.csv")
    largo = pd.read_parquet(path("resultados") / "comentario_temas.parquet")
    ref_file = ROOT / cfg()["entrada"]["comentarios"]
    ref = pd.read_csv(ref_file, dtype={"id": str})
    has_ref = {"temas_ref", "polaridad_ref"} <= set(ref.columns)
    out = {"convergencia_ig": {"n": len(conv), "pct_convergio": float(conv["convergio"].mean()),
                               "pasos": conv["n_steps"].value_counts().to_dict(),
                               "ratio_delta_mediana": float(conv["ratio_delta"].median()),
                               "ratio_delta_max": float(conv["ratio_delta"].max())}}
    out["deletion"] = val.deletion_test(cl, attrs)
    print("  deletion test listo")
    out["shap"] = val.shap_comparison(cl, attrs)
    print("  SHAP listo")
    atajos = val.shortcut_review(attrs)
    atajos.to_csv(path("resultados") / "validacion_atajos.csv", index=False)
    if has_ref:
        out["temas"], muestra = val.topic_review(largo, ref)
        muestra.to_csv(path("resultados") / "validacion_muestra_temas.csv", index=False)
        out["sentimiento_vs_referencia"] = val.sentiment_vs_ref(cl, ref)
    (path("resultados") / "validacion.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    val.write_report(out, atajos, muestra if has_ref else None, path("resultados") / "validacion.md")
    print(json.dumps({k: v for k, v in out.items() if k != "temas"}, indent=1, ensure_ascii=False, default=str))
    if has_ref:
        print({k: v for k, v in out["temas"].items() if k != "mapeo_tema_a_referencia"})


PASOS = {1: paso1, 2: paso2, 3: paso3, 4: paso4, 5: paso5, 6: paso6, 7: paso7, 8: paso8, 9: paso9}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=1)
    ap.add_argument("--hasta", type=int, default=max(PASOS))
    a = ap.parse_args()
    for k in range(a.desde, a.hasta + 1):
        t0 = time.time()
        PASOS[k]()
        print(f"    ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
