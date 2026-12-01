# Tarea 3 — ConvNeXt: una CNN con diseño de Transformer

**Modelos elegido:** ConvNeXt (Liu et al., CVPR 2022) — categoría *Vision Transformers*,
descripción en la tabla de la enunciación: *"CNN tipo Transformer"*.

**Qué contiene este entregable**

| Punto de la tarea | Dónde está |
|---|---|
| (25 %) Explicar cada capa de la red | `docs/informe_capas.md` (capítulo 1 capa por capa) + diapositivas 7, 8 y 9 |
| (75 %) Implementar la topología, entrenamiento y prueba funcional | `src/` completo + `results/` (métricas reales) |
| Presentación | `slides/output/ConvNeXt_Tarea3.pptx` (15 diapositivas) y PDF |
| Guion de exposición (3 personas, 10 min) | `docs/guion_presentacion.md` |

> **No se usa MNIST** (vetado en la enunciación). El dataset es **CIFAR-10**.

---

## 1. Estructura del proyecto

```
trabajo3/
├── Tarea3.odt                     enunciación
├── README.md                      este archivo
├── requirements.txt
├── src/
│   ├── model.py                   ConvNeXt (desde cero), control CNN, conteo de MACs
│   ├── data.py                    CIFAR-10, augmentación, Mixup/CutMix
│   ├── train.py                   entrenamiento (AdamW, coseno, LayerScale, DropPath)
│   ├── evaluate.py                prueba funcional: accuracy, macro-F1, confusión
│   ├── visualize.py               Grad-CAM y rejillas de predicciones
│   ├── gradcam.py                 Grad-CAM (etapa 2) y superposición de saliencia
│   ├── demo.py                    predicción por consola (una imagen o una de test)
│   ├── serve.py                   servidor de la demo web interactiva
│   └── utils.py                   semilla, métricas, checkpoint, registro
├── web/                           frontend de la demo (HTML + CSS + JS, sin deps)
├── scripts/
│   ├── fetch_cifar10.py           descarga CIFAR-10 (espejo de Hugging Face → formato oficial)
│   ├── layer_table.py             tabla de capas con formas y parámetros exactos
│   └── make_figures.py            genera todas las figuras de la presentación
├── slides/                        código de la presentación (PptxGenJS)
│   ├── slide-01.js … slide-15.js
│   ├── _common.js  _data.js  compile.js
│   └── output/ConvNeXt_Tarea3.pptx
├── figures/                       figuras PNG (200 dpi) usadas en las diapositivas
├── results/                       logs, checkpoints y métricas de las corridas
├── docs/
│   ├── informe_capas.md           Punto 1: explicación de cada capa
│   └── guion_presentacion.md      guion de exposición (3 personas, 3 bloques, 10 min)
└── logs/                          salida de consola del entrenamiento
```

---

## 2. Reproducir el proyecto

### 2.1 Entorno

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Probado con Python 3.14, PyTorch 2.15 (CPU) y torchvision 0.29.

### 2.2 Datos

```bash
python scripts/fetch_cifar10.py --root data
```

Descarga CIFAR-10 desde un espejo rápido de Hugging Face y lo reescribe en el formato
binario oficial (`data/cifar-10-batches-py`), compatible con `torchvision.datasets.CIFAR10`.

### 2.3 Entrenamiento (modelo principal)

```bash
python src/train.py --model convnext_cifar --epochs 12 \
    --train-subset 20000 --val-size 5000 --batch-size 128 \
    --workers 2 --threads 3 --aug light --mixup-prob 0.0 \
    --lr 4e-3 --warmup-epochs 1 --drop-path 0.1 \
    --out results/convnext_cifar
```

### 2.4 Control: mismo protocolo, bloque CNN clásico

```bash
python src/train.py --model cnn_block_cifar --epochs 12 \
    --train-subset 20000 --val-size 5000 --batch-size 128 \
    --workers 2 --threads 3 --aug light --mixup-prob 0.0 \
    --lr 1e-3 --warmup-epochs 1 \
    --out results/cnn_block_cifar
```

### 2.5 Prueba funcional y figuras

```bash
python scripts/test_model.py                              # verificación de la implementación
python src/evaluate.py --run results/convnext_cifar --model convnext_cifar
python src/visualize.py --run results/convnext_cifar --model convnext_cifar
python scripts/layer_table.py --model convnext_cifar
python scripts/make_figures.py
```

`scripts/test_model.py` comprueba automáticamente: las formas de cada etapa, que la
conexión residual convierte el bloque en la identidad cuando `gamma → 0`, que el
gradiente llega a todos los parámetros, que la MLP con Conv 1×1 y la MLP con `Linear`
del paper dan **exactamente la misma salida**, y que los parámetros/MACs del
ConvNeXt-Tiny oficial coinciden con los del paper (28,6 M y 4,5 GFLOPs).

`scripts/fetch_cifar10.py` además **verifica la integridad del dataset** al
convertirlo: el formato oficial de CIFAR-10 aplana cada imagen por planos de canal
(R, G, B) y un orden equivocado produce imágenes de ruido que el modelo no puede
aprender.

### 2.6 Demo web interactiva (para la exposición)

```bash
python src/serve.py --port 8000     # abrir http://127.0.0.1:8000
```

Página única con: predicción en vivo (arrastrá una imagen → probabilidades + Grad-CAM),
matriz de confusión interactiva, métricas por clase, curvas de entrenamiento, protocolo
real y comparación con el control. Solo usa la librería estándar para el servidor.

### 2.7 Presentación

```bash
cd slides && node compile.js ./output/ConvNeXt_Tarea3.pptx
```

Requiere `pptxgenjs` (`npm install -g pptxgenjs`). Las diapositivas leen los
resultados desde `results/*.json` (`slides/_data.js`), de modo que si se repite el
entrenamiento basta recompilar para actualizar los números.

---

## 3. La arquitectura en el código

`src/model.py` implementa:

- `ConvNeXtBlock`: DWConv 7×7 → LayerNorm → MLP (GELU) → LayerScale (γ) → residual + DropPath.
- `ConvNeXt`: stem *patchify* + 4 etapas + downsamples + cabeza (LN + GAP + Linear).
- `CNNBlockNet`: control con la misma macro-arquitectura y bloque clásico.
- `CNNBaseline`: CNN de referencia con pooling.
- `MODEL_CONFIGS`: ConvNeXt-Tiny/Small/Base/Large (ImageNet) y las adaptaciones a 32×32.
- `estimate_macs`: conteo de MACs por imagen con *hooks*.

Variantes verificadas:

| Modelo | Parámetros | MACs/imagen | Referencia |
|---|---|---|---|
| ConvNeXt-Tiny (224×224, ImageNet) | 28,6 M | 4,46 G | paper: 28,6 M / 4,5 GFLOPs |
| ConvNeXt-Base (224×224) | 88,6 M | 15,35 G | paper: 88,6 M / 15,4 GFLOPs |
| ConvNeXt-CIFAR (32×32, la que entrenamos) | 12,21 M | 0,035 G | — |

---

## 4. Decisiones metodológicas

| Decisión | Motivo |
|---|---|
| CIFAR-10 en vez de MNIST | MNIST está vetado en la enunciación. |
| Validación aparte (5 000) y test intacto (10 000) | Selección del checkpoint sin tocar el test. |
| 12 épocas (8 + 4 de afinamiento) y 20 000 imágenes | El equipo es CPU compartido; el calendario completo del paper (300 épocas) cabe en `--epochs 300` y está documentado en el código. |
| Sin Mixup/CutMix y augmentación ligera | Con un calendario corto, la regularización fuerte retrasa la convergencia. El recipe completo está en `src/train.py` (activable con `--mixup-prob 0.5 --aug full`). |
| lr 4e-3 para ConvNeXt, 1e-3 para el control | Cada familia se entrena con su receta estándar: AdamW + wd 0,05 para ConvNeXt (sin decaimiento en sesgos y γ); el control tiene BatchNorm, que necesita una lr menor. |
| Mismo subconjunto, batch, épocas y optimizador para ambos modelos | La comparación aísla el **diseño del bloque**, no el presupuesto. |

---

## 5. Resultados

Ejecución de referencia (`results/convnext_cifar/summary.json`, `results/evaluation.json`):

| Métrica | Valor |
|---|---|
| Exactitud en el conjunto de prueba (10 000 imágenes) | **54,46 %** |
| Macro-F1 (promedio de las 10 clases) | **54,12 %** |
| Mejor época (validación) | 11 de 12 |
| Parámetros | 12,21 M |
| MACs por imagen | 0,035 G |
| Tiempo de entrenamiento (CPU) | **2 h 29 min** (78 min 47 s de 8 épocas + 70 min 40 s de 4 épocas de afinamiento) |

Curvas: la pérdida baja de forma sostenida (2,07 → 1,24) y la exactitud de validación
sube de 33 % a 55,7 %; en todo momento la validación sigue por detrás del
entrenamiento, sin sobreajuste.

Errores más frecuentes (por pares semánticamente cercanos): `tractor → automóvil`
(218 imágenes) y `gato → rana` (213 imágenes), de 1 000 imágenes por clase.

Comparación con el control de bloque CNN clásico (misma macro-arquitectura, mismos
datos, mismo calendario, comparación en la última época completada por ambos):

| | ConvNeXt | Control CNN clásico |
|---|---|---|
| Exactitud de validación (época 8) | **53,5 %** | 35,2 % |
| Exactitud en test | **54,5 %** | 34,5 % |
| Parámetros | **12,21 M** | 24,36 M |
| MACs por imagen | **0,035 G** | 0,082 G |

El control, con el doble de parámetros y sin LayerScale ni DropPath, además
sobreajusta antes: su validación se hunde entre las épocas 3 y 6 mientras el
entrenamiento sigue bajando. Los valores por época están en `results/*/history.json` y se reflejan en
la diapositiva 15.

**Demo interactiva:** `python src/serve.py --port 8000` levanta una página web con la
predicción en vivo (imagen → probabilidades + mapa de saliencia), la matriz de confusión
interactiva, las métricas por clase, las curvas y el protocolo. Es el apoyo visual para
la exposición: `python src/demo.py` hace lo mismo por consola.

Ver `logs/evaluate.log` para el detalle por clase y `figures/07_confusion.png` para la
matriz de confusión normalizada.

---

## 6. Referencias

- Z. Liu, H. Mao, B. Hu, et al. *A ConvNet for the 2020s.* CVPR 2022.
- K. He, X. Zhang, S. Ren, et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- A. Vaswani, N. Shazeer, N. Parmar, et al. *Attention Is All You Need.* NeurIPS 2017.
- A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* 2009. (MNIST — no usado).
