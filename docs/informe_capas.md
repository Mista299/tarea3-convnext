# Punto 1 — Explicación de cada capa de ConvNeXt

> **Modelo elegido:** ConvNeXt — *"A ConvNet for the 2020s"* (Z. Liu et al., CVPR 2022).
> Implementado desde cero en `src/model.py` (sin usar `torchvision.models`).

---

## 0. Idea general

ConvNeXt es una red convolucional **puramente convolucional** (no usa autoatención)
pero cuyo **bloque básico y su receta de entrenamiento están rediseñados con ideas
del Transformer**. La tesis del paper es que gran parte de la ventaja de los
Transformers de visión no venía del mecanismo de atención, sino de decisiones de
diseño (normalización, activación, bloque MLP, escalado de activaciones,
regularización y recipe de optimización).

La red se organiza así:

```
Entrada (3×32×32)
   │
   ▼
STEM: Conv 4×4 stride 4  +  LayerNorm          →  64×8×8
   │
   ▼
ETAPA 1: 3 × BloqueConvNeXt(64)                 →  64×8×8
   ▼  Downsample: LayerNorm + Conv 2×2 stride 2
ETAPA 2: 3 × BloqueConvNeXt(128)                → 128×4×4
   ▼  Downsample
ETAPA 3: 9 × BloqueConvNeXt(256)                → 256×2×2
   ▼  Downsample
ETAPA 4: 3 × BloqueConvNeXt(512)                → 512×1×1
   │
   ▼
CABEZA: LayerNorm + Global Average Pool + Linear(512→10)
```

Equivalente oficial para ImageNet (224×224): ConvNeXt-Tiny = etapas (3, 3, 9, 3),
canales (96, 192, 384, 768), **28,6 M parámetros y 4,5 GFLOPs por imagen**.

---

## 1. Capa por capa

### 1.1 Stem — *patchify* + LayerNorm

| Elemento | Detalle |
|---|---|
| Tipo | `Conv2d(3, 64, kernel_size=4, stride=4)` + `LayerNorm(64)` |
| Forma | `3×32×32` → `64×8×8` |
| Parámetros | 3 136 + 128 |
| Propósito | Convertir la imagen en una cuadrícula de parches (tokens) |

La convolución de 4×4 con paso 4 **no se solapa**: cada posición de la salida
corresponde exactamente a un parche de 4×4 de la imagen. Cada parche (4×4×3 = 48
números) se proyecta a un vector de 64 canales.

Este es el punto de contacto conceptual con el Transformer: la imagen deja de ser
una imagen y pasa a ser una **secuencia de tokens** (aquí 8×8 = 64 tokens). A partir
de aquí toda la red opera sobre tensores con eje de canales, no sobre imágenes.

El `LayerNorm` inicial estabiliza la escala de las activaciones antes del primer bloque.

### 1.2 Bloque ConvNeXt (la unidad que se repite 18 veces)

```
x ──┬──────────────────────────────► (+) ──► x_out
    │                                 ▲
    └─► DWConv 7×7 ─► LayerNorm ─► Linear(C→4C) ─► GELU ─► Linear(4C→C) ─► ×γ ─┘
```

| # | Capa | Tipo | Forma | Parámetros (etapa 1) | Función |
|---|---|---|---|---|---|
| 3 | Conv depthwise 7×7 | `Conv2d(64,64,k=7,p=3,groups=64)` | 64×8×8 → 64×8×8 | 3 200 | Mezcla **espacial** |
| 4 | LayerNorm | `LayerNorm(64)` | 64×8×8 | 128 | Normaliza por canal |
| 5 | MLP | `Linear(64→256)`, `GELU`, `Linear(256→64)` | 64×8×8 → 64×8×8 | 16 576 | Mezcla de **canales** |
| 6 | LayerScale | vector `γ` (64 valores) | — | 64 | Escala la rama residual |
| 7 | Conexión residual | suma | → 64×8×8 | 0 | Flujo de gradiente |

#### (a) Convolución depthwise 7×7 — la mezcla espacial

`groups = C` significa que **cada canal se procesa de forma independiente** con su
propio filtro de 7×7. Coste: `C × 49` parámetros (3 200 en la etapa 1) frente a
`C × C × 49` para una convolución densa equivalente (200 704). Es **62 veces más
barata** y, además, es la operación que aporta el campo receptivo amplio que el
paper, el paper lo describe como un "operador de rango largo barato".

Ventana 7×7 con padding 3 → la salida conserva la resolución.

#### (b) LayerNorm — la normalización

Se normaliza **por canal** (media y varianza sobre el eje de canales, por posición
espacial), no por lote como el BatchNorm. Consecuencias:

- Es independiente del tamaño del batch → se puede entrenar con batches pequeños.
- Es lo que usan los Transformers (pre-LN), por eso el bloque se parece a ellos.
- Evita la dependencia entre ejemplos del mismo batch.

En el código se implementa como `LayerNorm` sobre el eje de canales de un tensor
NCHW, que es exactamente la misma operación que el `nn.LayerNorm` oficial sobre el
tensor NDHWC (channels-last).

#### (c) MLP — la mezcla de canales

`Linear(C → 4C) → GELU → Linear(4C → C)`.

- Es **la misma MLP del bloque del Transformer**, y su razón de ser es la misma:
  mezclar información **entre canales** (en el Transformer, entre tokens).
- **No cambia la forma del tensor**: la entrada y la salida tienen los mismos `C`
  canales y la misma resolución. Toda la "mezcla de tokens" del Transformer se
  delega a las convoluciones; la MLP solo mezcla canales.
- El ratio de expansión es 4 en las etapas 3-4 y 2 en las etapas 1-2 (decisión del
  paper para reducir parámetros en las etapas baratas).

En el paper el MLP se implementa con `nn.Linear` sobre tensores channels-last. En
este proyecto se ofrece **ambas variantes** (`mlp_impl="conv"` por defecto, que usa
convoluciones 1×1 —matemáticamente idénticas y más rápidas en CPU— y
`mlp_impl="linear"`, que reproduce literalmente el paper). Con los mismos pesos, la
diferencia máxima en los logits entre ambas es **exactamente 0,0**.

#### (d) GELU — la activación

`GELU(x) = x · Φ(x)`, donde `Φ` es la función de distribución acumulada normal.
Es suave y no tiene el "corte" de ReLU; deja pasar un valor pequeño de gradiente
en la zona negativa, lo que mejora la propagación del gradiente en redes profundas.

#### (e) LayerScale (γ) — el control del residuo

Cada canal tiene un escalar entrenable `γ_c`, inicializado en **1e-6**. La salida
del bloque es:

```
x_out = x + γ ⊙ f(x)
```

Al inicio `γ ≈ 0`, así que el bloque es prácticamente la identidad y la señal se
propaga intacta. Durante el entrenamiento `γ` crece y el bloque va *"encendiendo"*
su transformación. Efecto: se estabiliza el entrenamiento de redes profundas
(18–36 bloques) y se mejora la precisión final.

Cuesta **64 parámetros en la etapa 1** y es de las piezas que más aportan al
rendimiento según los análisis del paper.

#### (f) DropPath (stochastic depth)

Durante el entrenamiento, la rama principal `f(x)` se multiplica por una máscara
binaria con probabilidad `1 − p`, y la máscara se reescala para conservar la
esperanza. La probabilidad `p` crece linealmente de 0 en la primera capa a 0,1 en la
última. Es regularización y obliga a que **varias rutas distintas** resuelvan el
problema.

#### (g) Conexión residual

`x_out = x + γ ⊙ f(x)`. Es lo que permite apilar 18 bloques sin degradar el
gradiente. Es la misma idea de ResNet, pero con la rama residual **escalada por γ**.

### 1.3 Downsampling entre etapas

| Tipo | `LayerNorm(C_prev)` + `Conv2d(C_prev → C_next, kernel=2, stride=2)` |
|---|---|
| Efecto | Resolución ÷ 2, canales × 2 |
| Etapa 1 → 2 | 64×8×8 → 128×4×4 (33 024 parámetros) |
| Etapa 2 → 3 | 128×4×4 → 256×2×2 (131 584 parámetros) |
| Etapa 3 → 4 | 256×2×2 → 512×1×1 (525 312 parámetros) |

A diferencia de ResNet, aquí **no hay BatchNorm** en el downsample: se normaliza con
LayerNorm, coherente con el resto del diseño. La convolution 2×2 con paso 2 hace el
submuestreo espacial (equivale a un pooling average 2×2 seguido de una proyección).

### 1.4 Cabeza (head)

| Tipo | `LayerNorm(512)` → `AdaptiveAvgPool2d(1)` → `Flatten` → `Linear(512 → 10)` |
|---|---|
| Parámetros | 1 024 + 5 130 = 6 154 |
| Propósito | Colapsar el mapa 512×1×1 a un vector y clasificar |

El *global average pooling* resume cada canal a un único número: la cabecera es
independiente de la resolución de entrada (permite usar 32×32 o 224×224 con el
mismo modelo entrenado).

---

## 2. Inventivo completo de parámetros (CIFAR-10, 12,21 M)

| Capa / operador | Forma | Parámetros |
|---|---|---|
| Stem: patchify Conv 4×4 s4 | 3×32×32 → 64×8×8 | 3 136 |
| Stem: LayerNorm | 64×8×8 | 128 |
| Etapa 1 (3 bloques) | 64×8×8 | 59 904 |
| Etapa 2 (3 bloques) | 128×4×4 | 218 112 |
| Downsample 1→2 | → 128×4×4 | 33 024 |
| Etapa 3 (9 bloques) | 256×2×2 | 4 852 224 |
| Downsample 2→3 | → 256×2×2 | 131 584 |
| Etapa 4 (3 bloques) | 512×1×1 | 6 380 544 |
| Downsample 3→4 | → 512×1×1 | 525 312 |
| Cabeza: LN + GAP + Linear | 512×1×1 → 10 | 6 154 |
| **Total** | | **12 210 122** |

Observaciones para la exposición:

- El **71 %** de los parámetros está en las etapas 3 y 4 (donde la MLP trabaja con
  256 y 512 canales).
- La convolución depthwise es la capa **más barata** del bloque: 3 200 parámetros en
  la etapa 1 frente a 16 576 de la MLP.
- Los downsamples (690 k parámetros) son un 6 % del total: casi todo el costo está en
  los bloques.

Comando para reproducir la tabla: `python scripts/layer_table.py --model convnext_cifar`.

---

## 3. Comparación con la CNN clásica (control del experimento)

Para aislar el efecto del **diseño del bloque**, se implementó un modelo de control
(`cnn_block_cifar`) con **la misma macro-arquitectura** (mismas etapas, mismos
canales, misma resolución) pero con el bloque clásico:

```
Conv 3×3 densa → BatchNorm → ReLU → Conv 3×3 densa → BatchNorm → ReLU → (+ residual)
```

| | ConvNeXt | Control CNN |
|---|---|---|
| Mezcla espacial | DWConv 7×7 | Conv 3×3 densa |
| Normalización | LayerNorm | BatchNorm |
| Activación | GELU | ReLU |
| Mezcla de canales | MLP (4×) | la propia conv 3×3 |
| Escala del residuo | LayerScale γ | ninguna |
| Regularización | DropPath | ninguna |
| Parámetros | 12,21 M | 24,36 M |
| MACs por imagen | 0,035 G | 0,082 G |

El control usa **el doble de parámetros y 2,4 veces más cómputo**: la diferencia no
está en el tamaño de la red, sino en cómo está construida.

---

## 4. Resultado experimental (CIFAR-10)

| Métrica | Valor |
|---|---|
| Exactitud en test (10 000 imágenes) | **54,46 %** |
| Macro-F1 | 54,12 % |
| Mejor época (validación) | 11 de 12 |
| Parámetros / MACs por imagen | 12,21 M / 0,035 G |

La red **sí aprende de forma sostenida**: la pérdida cae de 2,07 a 1,24 y la
exactitud de validación sube de 33 % a 55,7 %, manteniendo la validación por detrás
del entrenamiento (sin sobreajuste en estas 12 épocas).

Los errores se concentran en pares semánticamente cercanos: `tractor → automóvil`
(218 de 1 000) y `gato → rana` (213 de 1 000). Los mapas de Grad-CAM (`figures/09_gradcam.png`)
muestran que la saliencia se concentra sobre el objeto y no sobre el fondo.

El límite del resultado no es la arquitectura sino el **presupuesto de cómputo**: 12
épocas sobre 20 000 imágenes de 32×32 en CPU, frente a las 300 épocas sobre
ImageNet-1K del paper. El código permite recuperar el resultado completo con
`--epochs 300 --train-subset 45000`.

---

## 5. Referencias

- Z. Liu et al. *A ConvNet for the 2020s.* CVPR 2022. arXiv:2201.03545.
- K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
- A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* 2009. (MNIST — no usado).
- T. DeVries & G. Taylor. *Improved Regularization of Convolutional Networks.* BMVC 2017. (BatchNorm).
- D. Hendrycks & K. Gimpel. *Gaussian Error Linear Units (GELUs).* 2016.
