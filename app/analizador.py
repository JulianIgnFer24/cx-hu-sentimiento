"""Servicio de análisis: carga Gemma 4 E4B + adaptador LoRA una vez y procesa los comentarios en una cola.

Cada comentario pasa por el mismo modelo dos veces:
  1. con el adaptador -> sentimiento general (logits de 3 tokens);
  2. sin el adaptador -> temas (causas raíz) con el prompt de taxonomía, validación en código y fusión e5.
La taxonomía vive en la base: se lee al iniciar y cada tema nuevo se inserta al guardar el análisis.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gemma4"))

from . import db  # noqa: E402

ADAPTADOR = Path(os.getenv("CXHU_ADAPTADOR", ROOT / "outputs" / "gemma4-e4b-sentiment" / "seed43"))
NOMBRE_MODELO = "gemma-4-e4b-it + QLoRA (genético)"


class Analizador:
    def __init__(self) -> None:
        self.cola: queue.Queue[int] = queue.Queue()
        self.gpu = threading.Lock()
        self.estado = "apagado"          # apagado | cargando | listo | error
        self.error: str | None = None
        self.actual: int | None = None
        self.clf = self.tax = None
        self.modelo_id: int | None = None
        self.generar = None
        self.motor_causas = "transformers"

    # ------------------------------------------------------------------ ciclo de vida
    def iniciar(self) -> None:
        threading.Thread(target=self._trabajar, daemon=True, name="analizador").start()

    def _cargar(self) -> None:
        self.estado = "cargando"
        from infer_gemma4_sentiment import Gemma4Sentiment, TaxonomiaCausas

        from causas_llamacpp import GeneradorLlamaCpp

        self.clf = Gemma4Sentiment(ADAPTADOR)
        # Causas raíz: llama.cpp si el servidor está levantado (~5× más rápido); si no, transformers.
        llama = GeneradorLlamaCpp()
        self.generar = llama if llama.disponible() else None
        self.motor_causas = f"llama.cpp ({llama.url})" if self.generar else "transformers"
        self.tax = TaxonomiaCausas(ROOT / "db" / "_no_se_usa.json")
        self.tax.causas = db.temas_para_taxonomia()
        self.modelo_id = db.registrar_modelo(NOMBRE_MODELO, str(ADAPTADOR.relative_to(ROOT)))
        self.estado = "listo"

    def _trabajar(self) -> None:
        try:
            self._cargar()
        except Exception as e:  # noqa: BLE001
            self.estado, self.error = "error", f"{type(e).__name__}: {e}"
            traceback.print_exc()
            return
        for cid in db.pendientes():
            self.cola.put(cid)
        while True:
            try:
                cid = self.cola.get(timeout=10)
            except queue.Empty:
                # Comentarios que entraron por otro proceso (p. ej. el formulario público, app/publico.py).
                for p in db.pendientes():
                    self.cola.put(p)
                continue
            self.actual = cid
            try:
                self._procesar(cid)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                db.marcar_estado(cid, "error")
            finally:
                self.actual = None

    def _procesar(self, cid: int) -> None:
        from infer_gemma4_sentiment import analizar

        c = db.fila("SELECT texto, estado FROM comentario WHERE id = %s", (cid,))
        if not c or c["estado"] not in ("pendiente", "procesando"):
            return  # ya analizado (p. ej. encolado al recibirlo y otra vez al arrancar el servicio)
        db.marcar_estado(cid, "procesando")
        t0 = time.time()
        with self.gpu:
            res = analizar(self.clf, self.tax, c["texto"], generar=self.generar)
        db.guardar_analisis(cid, self.modelo_id, res, self.tax.causas, int((time.time() - t0) * 1000))

    # ------------------------------------------------------------------ API
    def encolar(self, cid: int) -> None:
        self.cola.put(cid)

    def explicar(self, texto: str) -> dict:
        """Integrated Gradients bajo demanda (no se guarda: es una estimación para inspeccionar)."""
        if self.estado != "listo":
            raise RuntimeError("el modelo todavía no está listo")
        import torch

        with self.gpu:
            try:
                return self.clf.integrated_gradients(texto, internal_batch_size=2)
            except torch.OutOfMemoryError as e:
                raise RuntimeError("no hay memoria de GPU libre para calcular la explicación") from e
            finally:
                torch.cuda.empty_cache()

    def info(self) -> dict:
        return {"estado": self.estado, "error": self.error, "en_cola": self.cola.qsize(),
                "procesando": self.actual, "adaptador": str(ADAPTADOR.relative_to(ROOT)),
                "motor_causas": self.motor_causas}
