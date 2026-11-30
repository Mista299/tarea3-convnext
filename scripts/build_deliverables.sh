#!/usr/bin/env bash
# Regenera los artefactos finales a partir de los checkpoints ya entrenados:
# prueba funcional -> visualizaciones -> figuras -> presentacion -> PDFs.
# Uso:  bash scripts/build_deliverables.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"

RUN="${RUN:-results/convnext_cifar}"
MODEL="${MODEL:-convnext_cifar}"

echo "== Verificacion de la implementacion =="
$PY scripts/test_model.py | tee logs/test_model.log

echo "== Prueba funcional (test completo) =="
$PY src/evaluate.py --run "$RUN" --model "$MODEL" --out results/evaluation.json \
    | tee logs/evaluate.log

echo "== Visualizaciones (Grad-CAM y rejillas) =="
$PY src/visualize.py --run "$RUN" --model "$MODEL"

echo "== Tabla de capas =="
$PY scripts/layer_table.py --model "$MODEL" | tee logs/layer_table.log

echo "== Figuras =="
$PY scripts/make_figures.py

echo "== Presentacion =="
cd slides
NODE_PATH="${NODE_PATH:-$(npm root -g)}" node compile.js ./output/ConvNeXt_Tarea3.pptx
if command -v soffice > /dev/null 2>&1; then
    soffice --headless --convert-to pdf --outdir ./output ./output/ConvNeXt_Tarea3.pptx > /dev/null 2>&1 || true
fi
cd "$ROOT"

echo "== Documentos PDF =="
$PY scripts/build_docs.py || true

echo "== Listo =="
