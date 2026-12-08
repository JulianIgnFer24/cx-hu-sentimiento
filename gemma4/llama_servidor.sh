#!/usr/bin/env bash
# Servidor de llama.cpp para la etapa de causas raíz (Gemma 4 E4B Q4_K_M, toda la red en GPU).
# Solo escucha en 127.0.0.1:8081. Lo usa la app (app/analizador.py) si está levantado.
cd "$(dirname "$0")/.."
exec third_party/llama.cpp/build/bin/llama-server -m models/gguf/gemma-4-e4b-it-Q4_K_M.gguf \
  -ngl 99 -c 8192 --host 127.0.0.1 --port 8081 --jinja --log-file models/gguf/llama-server.log
