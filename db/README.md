# Base de datos

El esquema está en [esquema.sql](esquema.sql). Es MariaDB 10.11 (compatible con MySQL 8), con tablas en tercera forma normal.

| Tabla | Qué guarda |
|---|---|
| `canal` | Por dónde llegó el comentario: `web`, `whatsapp` |
| `sentimiento` | Catálogo fijo: 0 `NEG`, 1 `NEU`, 2 `POS` (mismo orden que la salida del modelo) |
| `modelo` | Qué modelo y adaptador hizo cada análisis; uno solo está activo |
| `comentario` | El texto, el canal, la fecha y el estado (`pendiente`, `procesando`, `analizado`, `revision`, `error`) |
| `analisis` | Un análisis por comentario y modelo: sentimiento general, intentos, duración y si el comentario habla del hospital (`aplica`, con `motivo_no_aplica` cuando es falso) |
| `analisis_probabilidad` | Probabilidad de cada clase (una fila por clase) |
| `analisis_observacion` | Problemas que encontró la validación en código, si los hubo |
| `tema` | La taxonomía de temas (causas raíz), que crece con cada tema nuevo |
| `tema_alias` | Nombres propuestos por el modelo que se fusionaron con un tema existente, con su similitud |
| `mencion` | Cada aspecto que menciona un comentario: tema, polaridad propia y evidencia literal |

Las vistas `v_analisis_vigente` (análisis del modelo activo) y `v_tema_resumen` (menciones por tema y polaridad) calculan los totales. Ningún total se guarda.

## Instancia local

La primera vez, desde `CX-HU/`:

```bash
mariadb-install-db --no-defaults --datadir=$PWD/db/data --auth-root-authentication-method=socket --skip-test-db --user=$USER
```

```bash
db/iniciar.sh &
```

```bash
mariadb --socket=db/run/mysqld.sock -u $USER < db/esquema.sql
```

Después hay que crear el usuario de la app (`cxhu_app`, solo con SELECT, INSERT, UPDATE y DELETE sobre `cxhu`) y guardar sus datos en `CX-HU/.env` con las claves `CXHU_DB_HOST`, `CXHU_DB_PORT`, `CXHU_DB_USER`, `CXHU_DB_PASSWORD` y `CXHU_DB_NAME`. Ni `.env` ni `db/data/` se versionan.
