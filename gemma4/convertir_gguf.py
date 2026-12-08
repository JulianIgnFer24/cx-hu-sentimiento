"""Convierte models/gemma-4-e4b-it (checkpoint de Hugging Face) a GGUF para llama.cpp, sin quedarse sin RAM.

El conversor de llama.cpp pasa cada tensor a float32 antes de escribirlo. La tabla de embeddings por capa
de Gemma 4 E4B (262144 × 10752) son 5,6 GB en bf16 y 11,3 GB en float32: con 15 GB de RAM el proceso
muere. Este script usa el conversor oficial tal cual, salvo para ese tensor, que se lee del safetensors
y se escribe por bloques de filas (gguf.LazyChunkedTensor, el mismo mecanismo que usa llama.cpp para
otras tablas grandes). El resultado es idéntico; solo baja el pico de memoria.

    PYTHONPATH=third_party/llama.cpp/gguf-py:third_party/llama.cpp uv run python gemma4/convertir_gguf.py
    third_party/llama.cpp/build/bin/llama-quantize models/gguf/gemma-4-e4b-it-bf16.gguf \\
        models/gguf/gemma-4-e4b-it-Q4_K_M.gguf Q4_K_M
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
LLAMA = ROOT / "third_party" / "llama.cpp"
sys.path[:0] = [str(LLAMA / "gguf-py"), str(LLAMA)]

import gguf  # noqa: E402
from conversion.gemma import Gemma4Model  # noqa: E402

CHECKPOINT = ROOT / "models" / "gemma-4-e4b-it"
NOMBRE_HF = "model.language_model.embed_tokens_per_layer.weight"
FILAS_POR_BLOQUE = 8192   # 8192 × 10752 × 4 B ≈ 350 MB en float32 por bloque

_original = Gemma4Model.modify_tensors


def _bloque(inicio: int, fin: int):
    def cargar() -> np.ndarray:
        with safe_open(str(CHECKPOINT / "model.safetensors"), "pt") as f:
            return f.get_slice(NOMBRE_HF)[inicio:fin].to(torch.float32).numpy()
    return cargar


def modify_tensors(self, data_torch, name, bid):
    if "embed_tokens_per_layer" not in name:
        yield from _original(self, data_torch, name, bid)
        return
    filas, dim = (int(x) for x in data_torch.shape)
    bloques = [_bloque(i, min(i + FILAS_POR_BLOQUE, filas)) for i in range(0, filas, FILAS_POR_BLOQUE)]
    nombre = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD] + ".weight"
    yield nombre, gguf.LazyChunkedTensor(bloques, shape=(filas, dim), dtype=np.float32)


Gemma4Model.modify_tensors = modify_tensors

if __name__ == "__main__":
    import convert_hf_to_gguf

    salida = ROOT / "models" / "gguf" / "gemma-4-e4b-it-bf16.gguf"
    salida.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = ["convert_hf_to_gguf.py", str(CHECKPOINT), "--outtype", "bf16", "--outfile", str(salida)]
    convert_hf_to_gguf.main()
