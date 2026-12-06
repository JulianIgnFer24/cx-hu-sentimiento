# App de CX-HU

```bash
uv run python app/servidor.py      # http://localhost:8765
```

Corre solo en esta PC (127.0.0.1) y no guarda lo que se escribe. No agrega dependencias.

- **Probar el modelo:** sentimiento, explicación por palabras (Integrated Gradients y borrado) y temas de un comentario.
- **Tablero:** comentarios de `results/etapa2` con filtros por tema, tipo, confianza y texto, y descarga en CSV.

Requiere `models/` y `data/etapa2`, que no están en git: se generan con los scripts de `scripts/`.

"Confianza baja" significa que la clase predicha tiene menos de 80 %, también en los neutros (el pipeline solo marca así a negativos y positivos).
