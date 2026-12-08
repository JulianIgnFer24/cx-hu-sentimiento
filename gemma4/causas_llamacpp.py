"""Generación de causas raíz con llama.cpp (llama-server) en lugar de transformers.

Mismo modelo (Gemma 4 E4B, convertido a GGUF desde models/gemma-4-e4b-it y cuantizado a Q4_K_M),
mismo prompt y decodificación determinista (temperatura 0). Solo cambia el motor de inferencia:
la etapa de causas corre SIN adaptador, así que no hace falta llevar el LoRA a llama.cpp.

    third_party/llama.cpp/build/bin/llama-server -m models/gguf/gemma-4-e4b-it-Q4_K_M.gguf \\
        -ngl 99 -c 8192 --port 8081 --host 127.0.0.1
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

URL = os.getenv("CXHU_LLAMACPP_URL", "http://127.0.0.1:8081")


class GeneradorLlamaCpp:
    def __init__(self, url: str = URL, max_tokens: int = 1536):
        self.url, self.max_tokens = url.rstrip("/"), max_tokens
        self.ultima: dict = {}

    def disponible(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def __call__(self, system: str, user: str) -> str:
        cuerpo = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                  "temperature": 0, "top_k": 1, "max_tokens": self.max_tokens, "cache_prompt": True,
                  "chat_template_kwargs": {"enable_thinking": False}}  # igual que en transformers: sin razonamiento
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(cuerpo).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.load(r)
        t = out.get("timings", {})
        self.ultima = {"segundos": time.perf_counter() - t0, "tokens": out.get("usage", {}).get("completion_tokens"),
                       "tokens_por_s": t.get("predicted_per_second"), "prompt_tokens_por_s": t.get("prompt_per_second")}
        return out["choices"][0]["message"]["content"]
