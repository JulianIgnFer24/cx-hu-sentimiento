#!/usr/bin/env bash
# Inicia la instancia local de MariaDB del proyecto (sin servicio del sistema ni sudo).
# Datos en db/data, socket en db/run, escucha solo en 127.0.0.1:3307.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -S "$DIR/run/mysqld.sock" ] && mariadb-admin --socket="$DIR/run/mysqld.sock" ping >/dev/null 2>&1; then
  echo "MariaDB ya está corriendo"; exit 0
fi
mkdir -p "$DIR/run"
exec mariadbd --no-defaults --datadir="$DIR/data" --socket="$DIR/run/mysqld.sock" \
  --pid-file="$DIR/run/mysqld.pid" --bind-address=127.0.0.1 --port=3307 \
  --character-set-server=utf8mb4 --collation-server=utf8mb4_unicode_ci \
  --log-error="$DIR/run/error.log" --skip-name-resolve
