"""Qwen3-4B sin y con fine-tuning (LoRA, sin genético). Mismo prompt, decodificación y datos.
Hiperparámetros fijados de antemano; la época se elige en validación. Uso: base | lora --seed N"""
import argparse, json, random, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score, accuracy_score
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from cxhu.utils import ROOT

MD = ROOT / "models/qwen3-4b-instruct-2507"; OUT = ROOT / "results/etapa3_llm"
TIPOS = ["negativo", "neutro", "positivo"]
TEMAS = {"espera": "demoras para ser atendido", "trato_medico": "trato o atención de los médicos", "turnos": "pedir o conseguir turnos",
 "enfermeria": "enfermeras y enfermeros", "admision": "recepción, administración y trámites", "limpieza": "higiene del lugar",
 "informacion": "explicaciones y comunicación", "infraestructura": "edificio, equipamiento y comodidad", "cobertura": "obra social, cobros y autorizaciones",
 "estacionamiento": "lugar para estacionar", "estudios": "laboratorio, imágenes y resultados", "farmacia": "farmacia y medicamentos",
 "rehabilitacion": "kinesiología y rehabilitación", "vacunacion": "vacunas", "odontologia": "dentista", "cirugia": "cirugía ambulatoria",
 "generico": "opinión general sin un tema concreto"}
PT = 'Clasificá el sentimiento del texto como negativo, neutro o positivo. Neutro incluye textos informativos, preguntas o sin opinión clara. Respondé solo con JSON: {"tipo": "negativo|neutro|positivo"}'
PM = "Identificá los temas de los que habla el comentario de un paciente de un hospital. Puede haber uno o varios; usá generico solo si no hay ninguno concreto.\n" + "\n".join(f"- {k}: {v}" for k, v in TEMAS.items()) + '\nRespondé solo con JSON: {"temas": ["tema1", ...]}'
HP = dict(r=16, alpha=32, dropout=.05, lr=2e-4, epochs=3, batch=8, warmup=.1, weight_decay=.01)


def datos(parte):
    R = []
    c = pd.read_parquet(ROOT / f"data/raw/cardiff_es/{'validation' if parte == 'val' else parte}.parquet")
    R += [dict(id=f"c{i}", dom="cardiff", tarea="tipo", x=t, y=TIPOS[l]) for i, (t, l) in enumerate(zip(c.text, c.label))]
    s = pd.read_csv(ROOT / "datasets/sinteticos/comentarios_hospital.csv").merge(pd.read_csv(OUT / "particion_sinteticos.csv"), on="id")
    for r in s[s.parte == parte].itertuples():
        if r.polaridad_ref != "mix":
            R.append(dict(id=r.id, dom="sinteticos", tarea="tipo", x=r.texto, y={"neg": "negativo", "neu": "neutro", "pos": "positivo"}[r.polaridad_ref]))
        R.append(dict(id=r.id, dom="sinteticos", tarea="temas", x=r.texto, y=sorted(r.temas_ref.split("|"))))
    return R


def prompt(tok, r):
    return tok.apply_chat_template([{"role": "system", "content": PT if r["tarea"] == "tipo" else PM}, {"role": "user", "content": r["x"]}], tokenize=False, add_generation_prompt=True)


def parsear(s, tarea):
    try:
        v = json.loads(s[s.index("{"): s.rindex("}") + 1])[tarea]
        if tarea == "tipo": return v if v in TIPOS else None
        return sorted({t for t in v if t in TEMAS})
    except Exception: return None


@torch.no_grad()
def predecir(m, tok, R, bs=24):
    m.eval(); m.config.use_cache = True; orden = sorted(range(len(R)), key=lambda i: len(R[i]["x"])); S = [None] * len(R)
    for k in range(0, len(R), bs):
        ix = orden[k: k + bs]
        e = tok([prompt(tok, R[i]) for i in ix], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        o = m.generate(**e, max_new_tokens=64, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        for i, s in zip(ix, tok.batch_decode(o[:, e.input_ids.shape[1]:], skip_special_tokens=True)): S[i] = s
    return [dict(r, crudo=s, p=parsear(s, r["tarea"])) for r, s in zip(R, S)]


def metricas(P):
    M = {}
    for dom in ("cardiff", "sinteticos"):
        q = [r for r in P if r["dom"] == dom and r["tarea"] == "tipo"]
        y, p = [r["y"] for r in q], [r["p"] or "invalido" for r in q]
        M[f"tipo_{dom}"] = dict(n=len(q), f1_macro=f1_score(y, p, labels=TIPOS, average="macro", zero_division=0), accuracy=accuracy_score(y, p),
            f1=dict(zip(TIPOS, f1_score(y, p, labels=TIPOS, average=None, zero_division=0).tolist())),
            recall={t: float(np.mean([b == t for a, b in zip(y, p) if a == t])) for t in TIPOS}, invalidos=p.count("invalido"))
    q = [r for r in P if r["tarea"] == "temas"]
    B = lambda k: np.array([[t in (r[k] or []) for t in TEMAS] for r in q], int)
    Y, Z = B("y"), B("p"); con = Y.sum(0) > 0
    M["temas"] = dict(n=len(q), f1_micro=f1_score(Y, Z, average="micro", zero_division=0), f1_macro=f1_score(Y[:, con], Z[:, con], average="macro", zero_division=0),
        exacto=float((Y == Z).all(1).mean()), al_menos_uno=float(((Y * Z).sum(1) > 0).mean()), por_comentario=float(Z.sum(1).mean()), por_comentario_ref=float(Y.sum(1).mean()),
        f1=dict(zip(TEMAS, f1_score(Y, Z, average=None, zero_division=0).tolist())), soporte=dict(zip(TEMAS, Y.sum(0).tolist())), invalidos=sum(r["p"] is None for r in q))
    return M


def resumen(M): return f"tipo cardiff {M['tipo_cardiff']['f1_macro']:.3f} | tipo sint {M['tipo_sinteticos']['f1_macro']:.3f} | temas micro {M['temas']['f1_micro']:.3f} macro {M['temas']['f1_macro']:.3f}"


def main():
    a = argparse.ArgumentParser(); a.add_argument("modo", choices=["base", "lora"]); a.add_argument("--seed", type=int, default=1); a.add_argument("--smoke", action="store_true"); a = a.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MD, padding_side="left")
    m = AutoModelForCausalLM.from_pretrained(MD, dtype=torch.bfloat16, device_map="cuda")
    nombre = "base" if a.modo == "base" else f"lora_s{a.seed}"; res = dict(modelo=nombre, hp=HP if a.modo == "lora" else None); V = datos("val"); t0 = time.time()
    if a.smoke: V = V[:60] + V[-60:]
    if a.modo == "lora":
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=HP["dropout"], target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
        T = datos("train"); T = T[:40] + T[-40:] if a.smoke else T; E = []
        for r in T:
            p = tok(prompt(tok, r), add_special_tokens=False).input_ids
            E.append((p, tok(json.dumps({r["tarea"]: r["y"]}, ensure_ascii=False) + "<|im_end|>", add_special_tokens=False).input_ids))
        print("ejemplos", len(E), "largo máx", max(len(p) + len(y) for p, y in E), "entrenables", sum(p.numel() for p in m.parameters() if p.requires_grad), flush=True)
        par = [p for p in m.parameters() if p.requires_grad]; opt = torch.optim.AdamW(par, lr=HP["lr"], weight_decay=HP["weight_decay"])
        n = int(np.ceil(len(E) / HP["batch"])); tot = n * HP["epochs"]; sch = get_linear_schedule_with_warmup(opt, int(HP["warmup"] * tot), tot)
        m.enable_input_require_grads(); m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        D = ROOT / "models/qwen3_lora" / (("smoke_" if a.smoke else "") + nombre); res["epocas"] = []; mejor = -1
        for ep in range(1, HP["epochs"] + 1):
            m.train(); m.config.use_cache = False; random.shuffle(E); L = []
            for k in range(0, len(E), HP["batch"]):
                b = E[k: k + HP["batch"]]; w = max(len(p) + len(y) for p, y in b)
                ids = torch.full((len(b), w), tok.pad_token_id); att = torch.zeros_like(ids); lab = torch.full((len(b), w), -100)
                for i, (p, y) in enumerate(b):
                    z = len(p) + len(y); ids[i, :z] = torch.tensor(p + y); att[i, :z] = 1; lab[i, len(p):z] = torch.tensor(y)
                l = m(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss; l.backward()
                torch.nn.utils.clip_grad_norm_(par, 1.); opt.step(); sch.step(); opt.zero_grad(); L.append(l.item())
            M = metricas(predecir(m, tok, V)); sel = (M["tipo_cardiff"]["f1_macro"] + M["temas"]["f1_micro"]) / 2
            res["epocas"].append(dict(epoca=ep, loss=float(np.mean(L)), sel=sel, val=M)); print(nombre, "época", ep, f"loss {np.mean(L):.4f} {time.time() - t0:.0f}s", resumen(M), flush=True)
            if sel > mejor: mejor = sel; res["mejor_epoca"] = ep; m.save_pretrained(D)
        res["pico_gb"] = torch.cuda.max_memory_allocated() / 1e9
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(m, load_file(D / "adapter_model.safetensors"))
    PV = predecir(m, tok, V); res["val"] = metricas(PV); print(nombre, "VAL", resumen(res["val"]), flush=True)
    if a.smoke: print([(r["crudo"], r["y"]) for r in PV[:3] + PV[-3:]]); return
    PT_ = predecir(m, tok, datos("test")); res["test"] = metricas(PT_); res["segundos"] = time.time() - t0
    print(nombre, "TEST", resumen(res["test"]), f"{res['segundos']:.0f}s", flush=True)
    json.dump(res, open(OUT / f"{nombre}.json", "w"), ensure_ascii=False, indent=1)
    json.dump(PT_, open(OUT / f"pred_test_{nombre}.json", "w"), ensure_ascii=False)


main()
