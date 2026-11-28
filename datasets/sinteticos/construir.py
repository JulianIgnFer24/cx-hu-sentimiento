"""Construye datasets/sinteticos/comentarios_hospital.csv a partir de fuente/lote*.tsv.

Los comentarios son FICTICIOS: fueron redactados para desarrollar y validar el pipeline de
temas mientras no haya comentarios reales del Hospital. Cada uno trae una polaridad y temas
de referencia (puestos por quien los redactó) que sirven para medir el pipeline; no son
una anotación independiente.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
rows = []
for f in sorted((HERE / "fuente").glob("lote*.tsv")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        pol, temas, texto = line.split("\t")
        rows.append({"texto": texto.strip(), "polaridad_ref": pol, "temas_ref": temas, "lote": f.stem})
df = pd.DataFrame(rows)
assert not df["texto"].duplicated().any(), df[df["texto"].duplicated()]
df.insert(0, "id", [f"s{i:04d}" for i in range(1, len(df) + 1)])
df.insert(2, "origen", "sintetico")
df.to_csv(HERE / "comentarios_hospital.csv", index=False)
print(len(df), "comentarios")
print(df["polaridad_ref"].value_counts().to_dict())
temas = df["temas_ref"].str.split("|").explode().value_counts()
print(temas.to_dict())
print("con varios temas:", (df["temas_ref"].str.contains(r"\|")).sum())
