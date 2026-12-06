"""App local de CX-HU.   uv run python app/servidor.py   ->   http://localhost:8765

Solo biblioteca estándar. Escucha únicamente en 127.0.0.1: los comentarios no salen de la PC.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # todo se carga del disco
import servicio  # noqa: E402

ESTATICOS = Path(__file__).parent / "static"
TIPOS = {"index.html": "text/html", "app.js": "text/javascript", "app.css": "text/css"}
ESTADO = {"listo": False, "error": None}


def precargar():
    try:
        servicio.analizar("La doctora fue muy amable")
        ESTADO["listo"] = True
    except Exception as e:  # se muestra en la página
        traceback.print_exc()
        ESTADO["error"] = f"{type(e).__name__}: {e}"


class Manejador(BaseHTTPRequestHandler):
    def responder(self, codigo: int, cuerpo, tipo="application/json"):
        datos = cuerpo if isinstance(cuerpo, bytes) else json.dumps(cuerpo, ensure_ascii=False).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", f"{tipo}; charset=utf-8")
        self.send_header("Content-Length", str(len(datos)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'self'")
        self.end_headers()
        self.wfile.write(datos)

    def host_ok(self) -> bool:  # evita que otra página llegue a la app por DNS rebinding
        ok = self.headers.get("Host", "").rsplit(":", 1)[0] in ("localhost", "127.0.0.1")
        if not ok:
            self.responder(403, {"error": "Host no permitido"})
        return ok

    def do_GET(self):
        if not self.host_ok():
            return
        ruta = self.path.split("?")[0].lstrip("/") or "index.html"
        try:
            if ruta in TIPOS:
                self.responder(200, (ESTATICOS / ruta).read_bytes(), TIPOS[ruta])
            elif ruta == "api/estado":
                self.responder(200, ESTADO)
            elif ruta == "api/comentarios":
                self.responder(200, servicio.comentarios())
            else:
                self.responder(404, {"error": "No existe"})
        except Exception as e:
            traceback.print_exc()
            self.responder(500, {"error": str(e)})

    def do_POST(self):
        if not self.host_ok():
            return
        if self.path != "/api/analizar":
            return self.responder(404, {"error": "No existe"})
        # exigir JSON impide que un formulario de otro sitio dispare análisis
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return self.responder(415, {"error": "Se espera JSON"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 20_000:
                return self.responder(413, {"error": "El comentario es demasiado largo."})
            texto = json.loads(self.rfile.read(n))["texto"].strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.responder(400, {"error": "Pedido inválido"})
        if not any(c.isalnum() or ord(c) > 0x2000 for c in texto):
            return self.responder(400, {"error": "Escribí un comentario con al menos una palabra."})
        if len(texto) > servicio.MAX_CARACTERES:
            return self.responder(400, {"error": f"El máximo es de {servicio.MAX_CARACTERES} caracteres."})
        if not ESTADO["listo"]:
            return self.responder(503, {"error": ESTADO["error"] or "El modelo todavía se está cargando."})
        try:
            self.responder(200, servicio.analizar(texto))
        except Exception as e:
            traceback.print_exc()
            self.responder(500, {"error": f"No se pudo analizar: {e}"})

    def log_message(self, *a):  # no registrar pedidos
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=8765)
    puerto = ap.parse_args().puerto
    threading.Thread(target=precargar, daemon=True).start()
    print(f"CX-HU en http://localhost:{puerto}  (Ctrl+C para salir)", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", puerto), Manejador).serve_forever()
    except KeyboardInterrupt:
        pass
