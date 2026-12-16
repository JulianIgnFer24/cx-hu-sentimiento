"""Inferencia con Gemma 4 E4B: sentimiento (con el adaptador LoRA) y causas raíz (sin adaptador).

Un solo modelo base en memoria y dos modos:
- `predict(texts)`: adaptador activo; un forward y los 3 logits de la etiqueta → probabilidades.
- `forward_logits(input_ids, attention_mask)`: lo mismo sobre tensores, para Captum.
- `causas(text)`: adaptador DESACTIVADO; el modelo genera el JSON de menciones con el prompt de
  `prompts/clasificacion_causas.txt` y las causas nuevas se fusionan con las existentes por
  similitud de embeddings (multilingual-e5-base) en `TaxonomiaCausas`.

Uso:
    uv run python gemma4/infer_gemma4_sentiment.py --adapter outputs/gemma4-e4b-sentiment "texto 1" "texto 2"
    uv run python gemma4/infer_gemma4_sentiment.py --adapter ... --ig "texto"       # atribuciones por token
    uv run python gemma4/infer_gemma4_sentiment.py --adapter ... --causas "texto"   # causas raíz
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
PROMPT_CAUSAS = (HERE / "prompts" / "clasificacion_causas.txt").read_text(encoding="utf-8")
LISTA_NEGRA = ["mal", "buen", "demora", "rapid", "lent", "caro", "barat", "excelente", "pesim", "falta"]


class Gemma4Sentiment:
    def __init__(self, adapter_dir: str | Path, base=None, tok=None):
        self.tok = tok or C.load_tokenizer()
        self.model = PeftModel.from_pretrained(base or C.load_base_model(), str(adapter_dir)).eval()
        self.lid = torch.tensor(C.label_ids(self.tok), device="cuda")

    # ------------------------------------------------------------------ sentimiento
    def predict(self, texts: list[str]) -> list[dict]:
        logits = C.class_logits(self.model, self.tok, texts)
        probs = torch.softmax(torch.tensor(logits), -1).numpy()
        return [{"label": C.ID2LABEL[int(p.argmax())], "probs": dict(zip(C.ID2LABEL.values(), map(float, p)))}
                for p in probs]

    def forward_logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """[batch, 3] logits NEG/NEU/POS en el último token real (padding a la derecha)."""
        last = attention_mask.sum(1) - 1
        return C.logits_at(self.model, input_ids, attention_mask, last.unsqueeze(1), self.lid)[:, 0]

    def encode(self, text: str):
        ids = C.encode_prompts(self.tok, [text])[0]
        return C.pad_batch([ids], self.tok.pad_token_id)[:2]

    def integrated_gradients(self, text: str, target: int | None = None, n_steps: int = 32, internal_batch_size: int = 8):
        """Atribuciones por token con LayerIntegratedGradients sobre embed_tokens.
        Línea de base: los tokens del texto reemplazados por <pad>; la plantilla se conserva.
        Nota: Gemma 4 también suma embeddings por capa calculados desde los ids; esos no se
        interpolan (son los del texto real), así que IG mide solo el camino de embed_tokens."""
        from captum.attr import LayerIntegratedGradients

        ids, att = self.encode(text)
        txt_ids = self.tok.encode(text, add_special_tokens=False)
        seq = ids[0].tolist()
        start = next(i for i in range(len(seq)) if seq[i: i + len(txt_ids)] == txt_ids)
        base_ids = ids.clone()
        base_ids[0, start: start + len(txt_ids)] = self.tok.pad_token_id
        with torch.no_grad():
            pred = int(self.forward_logits(ids, att).argmax())
        target = pred if target is None else target
        lm = C.lm_of(self.model)
        lig = LayerIntegratedGradients(lambda i, a: self.forward_logits(i, a), lm.model.embed_tokens)
        attr, delta = lig.attribute(ids, baselines=base_ids, additional_forward_args=(att,), target=target,
                                    n_steps=n_steps, internal_batch_size=internal_batch_size, return_convergence_delta=True)
        a = attr.sum(-1)[0, start: start + len(txt_ids)].float().cpu().numpy()
        toks = self.tok.convert_ids_to_tokens(txt_ids)
        return {"pred": C.ID2LABEL[pred], "target": C.ID2LABEL[target], "tokens": toks,
                "atribuciones": a.tolist(), "delta_convergencia": float(delta.abs().max())}

    # ------------------------------------------------------------------ causas raíz
    @torch.no_grad()
    def generar_sin_adaptador(self, system: str, user: str, max_new_tokens: int = 1536) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
        with self.model.disable_adapter():
            out = C.lm_of(self.model).generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                                use_cache=True, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


class TaxonomiaCausas:
    """Taxonomía de causas raíz que crece: cada causa nueva se compara por similitud de embeddings
    con las existentes; si supera `umbral` se fusiona con la más parecida, si no se agrega."""

    def __init__(self, path: str | Path, umbral: float = 0.92, top_k: int = 12, n_frecuentes: int = 4):
        from sentence_transformers import SentenceTransformer

        self.path, self.umbral, self.top_k, self.n_frec = Path(path), umbral, top_k, n_frecuentes
        self.causas: list[dict] = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        self.emb = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")

    def _vec(self, textos, prefijo):
        return self.emb.encode([f"{prefijo}: {t}" for t in textos], normalize_embeddings=True)

    def _vec_causas(self):
        return self._vec([f"{c['nombre']}: {c['definicion']}" for c in self.causas], "passage")

    def candidatas(self, comentario: str) -> list[dict]:
        if not self.causas:
            return []
        sims = self._vec_causas() @ self._vec([comentario], "query")[0]
        idx = list(np.argsort(-sims)[: self.top_k])
        frec = sorted(range(len(self.causas)), key=lambda i: -self.causas[i]["frecuencia"])[: self.n_frec]
        return [self.causas[i] for i in dict.fromkeys(idx + frec)]

    def incorporar(self, nueva: dict, evidencia: str) -> tuple[str, str, float]:
        """Devuelve (id final, 'fusionada'|'nueva', similitud con la más parecida)."""
        sim, j = 0.0, None
        if self.causas:
            sims = self._vec_causas() @ self._vec([f"{nueva['nombre']}: {nueva['definicion']}"], "passage")[0]
            j = int(sims.argmax()); sim = float(sims[j])
        if j is not None and sim >= self.umbral:
            c = self.causas[j]
            c["frecuencia"] += 1
            c.setdefault("alias", []).append(nueva["nombre"])
            if len(c["ejemplos"]) < 5:
                c["ejemplos"].append(evidencia)
            return c["id"], "fusionada", sim
        self.causas.append({"id": nueva["nombre"], "nombre": nueva["nombre"].replace("_", " ").capitalize(),
                            "definicion": nueva["definicion"], "ejemplos": [evidencia], "frecuencia": 1, "alias": []})
        return nueva["nombre"], "nueva", sim

    def sumar(self, causa_id: str, evidencia: str) -> None:
        for c in self.causas:
            if c["id"] == causa_id:
                c["frecuencia"] += 1
                if len(c["ejemplos"]) < 5:
                    c["ejemplos"].append(evidencia)

    def guardar(self) -> None:
        C.save_json(self.causas, self.path)


def normalizar(salida: dict, cands: list[dict]) -> dict:
    """Corrige errores de forma del LLM antes de validar, sin cambiar sus decisiones:
    - acepta la causa por id, por nombre o con espacios en vez de guiones bajos;
    - descarta de `evaluacion_candidatas` las causas que no estaban entre las candidatas o repetidas;
    - completa como `aplica: false` las candidatas que el modelo no evaluó.
    Lo que sigue siendo inconsistente (p. ej. elegir una causa marcada como que no aplica) lo rechaza `validar`."""
    clave = lambda s: re.sub(r"[\s_]+", "_", str(s or "").strip().lower())
    a_id = {}
    for c in cands:
        a_id[clave(c["id"])] = c["id"]
        a_id[clave(c["nombre"])] = c["id"]
    for m in salida.get("menciones", []) or []:
        if not isinstance(m, dict):
            continue
        if m.get("causa_id") is not None:
            m["causa_id"] = a_id.get(clave(m["causa_id"]), m["causa_id"])
        vistas, ev = set(), []
        for e in m.get("evaluacion_candidatas") or []:
            cid = a_id.get(clave(e.get("causa_id"))) if isinstance(e, dict) else None
            if cid and cid not in vistas:
                vistas.add(cid)
                ev.append({**e, "causa_id": cid})
        ev += [{"causa_id": c["id"], "aplica": False, "completada": True} for c in cands if c["id"] not in vistas]
        m["evaluacion_candidatas"] = ev
    return salida


def validar(salida: dict, comentario: str, cands: list[dict]) -> list[str]:
    """Validaciones en código del documento de la taxonomía (no dependen del LLM)."""
    errores, ids = [], {c["id"] for c in cands}
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    sobre = salida.get("es_sobre_el_hospital")
    if not isinstance(sobre, bool):
        errores.append(f"es_sobre_el_hospital debe ser true o false: {sobre!r}")
    elif not sobre and (salida.get("menciones") or not salida.get("motivo_no_aplica")):
        errores.append("no es sobre el hospital pero trae menciones o no explica el motivo")
    for m in salida.get("menciones", []):
        if norm(m.get("evidencia", "")) not in norm(comentario):
            errores.append(f"evidencia no literal: {m.get('evidencia')!r}")
        ev = m.get("evaluacion_candidatas", [])
        if sorted(e.get("causa_id") for e in ev) != sorted(ids):
            errores.append("evaluacion_candidatas no cubre exactamente las candidatas")
        aplica = {e.get("causa_id"): e.get("aplica") for e in ev}
        if m.get("decision") == "existente":
            if m.get("causa_id") not in ids or m.get("causa_nueva") is not None or not aplica.get(m.get("causa_id")):
                errores.append(f"decisión 'existente' inconsistente: {m.get('causa_id')}")
        elif m.get("decision") == "nueva":
            n = m.get("causa_nueva") or {}
            if m.get("causa_id") is not None or not n or any(aplica.values()):
                errores.append("decisión 'nueva' inconsistente")
            elif not re.fullmatch(r"[a-z0-9áéíóúñ]+(_[a-z0-9áéíóúñ]+){0,3}", n.get("nombre", "")):
                errores.append(f"nombre no es snake_case de 1 a 4 palabras: {n.get('nombre')}")
            elif any(w in n["nombre"] for w in LISTA_NEGRA):
                errores.append(f"nombre con valoración: {n['nombre']}")
        else:
            errores.append(f"decisión desconocida: {m.get('decision')}")
        if m.get("polaridad") not in ("POS", "NEG", "NEU"):
            errores.append(f"polaridad inválida: {m.get('polaridad')}")
    return errores


def analizar(clf: Gemma4Sentiment, tax: TaxonomiaCausas, comentario: str, reintentos: int = 1, generar=None) -> dict:
    """Sentimiento (adaptador) + causas raíz (sin adaptador) con validación y fusión.
    `generar(system, user) -> str` permite cambiar el motor de la generación de causas (p. ej. llama.cpp);
    por defecto es el mismo modelo de transformers con el adaptador desactivado."""
    generar = generar or clf.generar_sin_adaptador
    sent = clf.predict([comentario])[0]
    cands = tax.candidatas(comentario)
    vis = [{k: c[k] for k in ("id", "nombre", "definicion", "ejemplos")} for c in cands]
    user = (f"<causas_candidatas>\n{json.dumps(vis, ensure_ascii=False, indent=1)}\n</causas_candidatas>\n\n"
            f"<comentario>\n{comentario}\n</comentario>")
    for intento in range(reintentos + 1):
        crudo = generar(PROMPT_CAUSAS, user)
        try:
            salida = normalizar(json.loads(crudo[crudo.index("{"): crudo.rindex("}") + 1]), cands)
            errores = validar(salida, comentario, cands)
        except Exception as e:  # noqa: BLE001
            salida, errores = None, [f"JSON inválido: {e}"]
        if not errores:
            break
    sobre = (salida or {}).get("es_sobre_el_hospital") if not errores else None
    res = {"comentario": comentario, "sentimiento": sent, "sentimiento_llm": (salida or {}).get("sentimiento_general"),
           # None = no se pudo decidir (la respuesta no pasó la validación); se trata como que aplica
           "es_sobre_el_hospital": sobre, "motivo_no_aplica": (salida or {}).get("motivo_no_aplica") if sobre is False else None,
           "menciones": [], "revision": errores, "intentos": intento + 1,
           # respuesta tal cual la devolvió el modelo en el último intento, para revisar a mano
           "respuesta_modelo": crudo if errores else None}
    for m in (salida or {}).get("menciones", []) if not errores else []:
        if m["decision"] == "existente":
            cid, como, sim = m["causa_id"], "existente", None
            tax.sumar(cid, m["evidencia"])
        else:
            cid, como, sim = tax.incorporar(m["causa_nueva"], m["evidencia"])
        res["menciones"].append({"causa": cid, "polaridad": m["polaridad"], "evidencia": m["evidencia"],
                                 "origen": como, "similitud": sim, "confianza": m.get("confianza"),
                                 "nombre_propuesto": (m.get("causa_nueva") or {}).get("nombre")})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--ig", action="store_true", help="imprime atribuciones IG por token")
    ap.add_argument("--causas", action="store_true", help="detecta causas raíz (sin adaptador)")
    ap.add_argument("--taxonomia", default=str(C.ROOT / "results" / "gemma4" / "taxonomia.json"))
    ap.add_argument("texts", nargs="+")
    args = ap.parse_args()
    clf = Gemma4Sentiment(args.adapter)
    for text, p in zip(args.texts, clf.predict(args.texts)):
        print(text, "→", p["label"], {k: round(v, 3) for k, v in p["probs"].items()})
    if args.ig:
        for text in args.texts:
            r = clf.integrated_gradients(text)
            print(f"\nIG · {text} · objetivo {r['target']} · delta {r['delta_convergencia']:.3f}")
            for t, a in zip(r["tokens"], r["atribuciones"]):
                print(f"  {t:>15} {a:+.3f}")
    if args.causas:
        tax = TaxonomiaCausas(args.taxonomia)
        for text in args.texts:
            print(json.dumps(analizar(clf, tax, text), ensure_ascii=False, indent=1))
        tax.guardar()


if __name__ == "__main__":
    main()
