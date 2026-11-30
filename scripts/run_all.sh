#!/usr/bin/env bash
# Ejecucion completa del proyecto: datos -> entrenamiento -> evaluacion -> figuras -> presentacion.
# Uso:  bash scripts/run_all.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"

echo "== 1. Datos =="
$PY scripts/fetch_cifar10.py --root data

echo "== 2. Entrenamiento: ConvNeXt (modelo principal) =="
$PY src/train.py --model convnext_cifar --epochs 12 \
    --train-subset 20000 --val-size 5000 --batch-size 128 \
    --workers 2 --threads 3 --aug light --mixup-prob 0.0 \
    --lr 4e-3 --warmup-frac 0.1 --drop-path 0.1 \
    --out results/convnext_cifar 2>&1 | tee logs/train_convnext_cifar.log

echo "== 3. Entrenamiento: control CNN clasico =="
$PY src/train.py --model cnn_block_cifar --epochs 12 \
    --train-subset 20000 --val-size 5000 --batch-size 128 \
    --workers 2 --threads 3 --aug light --mixup-prob 0.0 \
    --lr 1e-3 --warmup-frac 0.1 \
    --out results/cnn_block_cifar 2>&1 | tee logs/train_cnn_block_cifar.log

echo "== 4. Verificacion de la implementacion =="
$PY scripts/test_model.py | tee logs/test_model.log

echo "== 5. Prueba funcional =="
$PY src/evaluate.py --run results/convnext_cifar --model convnext_cifar \
    --out results/evaluation.json | tee logs/evaluate.log

echo "== 6. Visualizaciones (Grad-CAM y rejillas) =="
$PY src/visualize.py --run results/convnext_cifar --model convnext_cifar

echo "== 7. Tabla de capas =="
$PY scripts/layer_table.py --model convnext_cifar | tee logs/layer_table.log

echo "== 8. Figuras =="
$PY scripts/make_figures.py

echo "== 9. Presentacion =="
cd slides
NODE_PATH="${NODE_PATH:-$(npm root -g)}" node compile.js ./output/ConvNeXt_Tarea3.pptx
# PDF de respaldo (para proyectar si falla PowerPoint)
if command -v soffice > /dev/null 2>&1; then
    soffice --headless --convert-to pdf --outdir ./output ./output/ConvNeXt_Tarea3.pptx > /dev/null 2>&1 || true
fi
cd "$ROOT"

echo "== 10. Documentos PDF (informe y guion) =="
$PY scripts/build_docs.py || true

echo "== Listo =="
