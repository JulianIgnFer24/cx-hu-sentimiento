"""Link público para el formulario de opiniones (app/publico.py), manejado desde el panel.

Levanta dos procesos y los apaga juntos:
  1. el formulario público, en 127.0.0.1:8771 (solo acepta enviar comentarios);
  2. un túnel rápido de Cloudflare (cloudflared, sin cuenta) que da un link https://….trycloudflare.com
     hacia ese puerto. No hace falta abrir puertos en el router. El link cambia cada vez que se genera.
"""
from __future__ import annotations

import os
import re
import shutil
import json
import socket
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUERTO = int(os.getenv("CXHU_PUERTO_PUBLICO", "8771"))
LOG = ROOT / "logs" / "enlace.log"
METRICAS = int(os.getenv("CXHU_PUERTO_METRICAS_TUNEL", "8772"))
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _cloudflared() -> str | None:
    local = ROOT / "third_party" / "cloudflared" / "cloudflared"
    return str(local) if local.exists() else shutil.which("cloudflared")


def _puerto_ocupado() -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", PUERTO)) == 0


class Enlace:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.formulario: subprocess.Popen | None = None
        self.tunel: subprocess.Popen | None = None
        self.url: str | None = None
        self.error: str | None = None
        self.ultimo_error: str | None = None

    def _url_desde_metricas(self) -> None:
        """cloudflared informa el link en /quicktunnel; más confiable que esperar la línea en su log."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{METRICAS}/quicktunnel", timeout=0.5) as r:
                host = json.load(r).get("hostname")
            if host:
                self.url = f"https://{host}"
        except Exception:  # noqa: BLE001 (todavía no está listo)
            pass

    def info(self) -> dict:
        if not self.url and self.tunel and self.tunel.poll() is None:
            self._url_desde_metricas()
        if self.tunel and self.tunel.poll() is not None and not self.error:
            if self.ultimo_error and "429" in self.ultimo_error:
                self.error = "Cloudflare limitó la creación de links por unos minutos. Probá de nuevo más tarde."
            else:
                self.error = "El túnel se cerró. Generá un link nuevo."
            self.url = None
            self._apagar_formulario()
        if self.error:
            estado = "error"
        elif self.url:
            estado = "activo"
        elif self.tunel and self.tunel.poll() is None:
            estado = "iniciando"
        else:
            estado = "apagado"
        return {"estado": estado, "url": self.url, "error": self.error}

    def iniciar(self) -> dict:
        with self.lock:
            if self.tunel and self.tunel.poll() is None:
                return self.info()
            self.url = self.error = self.ultimo_error = None
            exe = _cloudflared()
            if not exe:
                self.error = "No se encontró cloudflared (third_party/cloudflared/cloudflared)."
                return self.info()
            LOG.parent.mkdir(exist_ok=True)
            if not _puerto_ocupado():
                self.formulario = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "app.publico:app", "--host", "127.0.0.1", "--port", str(PUERTO)],
                    cwd=ROOT, stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
            self.tunel = subprocess.Popen(
                [exe, "tunnel", "--no-autoupdate", "--metrics", f"127.0.0.1:{METRICAS}", "--url", f"http://127.0.0.1:{PUERTO}"],
                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            threading.Thread(target=self._leer, args=(self.tunel,), daemon=True).start()
            return self.info()

    def _leer(self, proc: subprocess.Popen) -> None:
        with open(LOG, "a") as log:
            for linea in proc.stderr:
                log.write(linea)
                log.flush()
                if " ERR " in linea or "failed" in linea:
                    self.ultimo_error = linea.strip()
                if not self.url and (m := URL_RE.search(linea)):
                    self.url = m.group(0)

    def _apagar_formulario(self) -> None:
        p, self.formulario = self.formulario, None
        if p and p.poll() is None:
            p.terminate()

    def detener(self) -> dict:
        with self.lock:
            for p in (self.tunel, self.formulario):
                if p and p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(5)
                    except subprocess.TimeoutExpired:
                        p.kill()
            self.tunel = self.formulario = None
            self.url = self.error = None
            return self.info()
