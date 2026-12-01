#!/usr/bin/env python3
"""
Genera todas las figuras de la presentacion (PNG de alta resolucion).

Las figuras se dibujan a la MISMA medida en que se muestran en las diapositivas
(figsize en pulgadas = tamaño en el slide), de modo que los textos quedan
legibles tal cual se ven proyectados.

Figuras:
  01_arquitectura      macro-arquitectura de ConvNeXt (4 etapas, formas y canales)
  02_bloque            detalle del bloque ConvNeXt (DWConv -> LN -> MLP -> LayerScale)
  03_cambios           los 4 cambios de diseno frente a una CNN clasica
  04_depthwise         como funciona una convolucion depthwise 7x7
  05_pipeline          pipeline de datos y de entrenamiento
  06_curvas            curvas de entrenamiento y validacion
  07_confusion         matriz de confusion
  08_clases            precision / recall / F1 por clase
  10_comparativa      ConvNeXt vs CNN clasica (accuracy, parametros, costo)

Uso:
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

FIG = Path("figures")
RESULTS = Path("results")

# --------------------------------------------------------------------------- #
#  Paleta (coincide con la paleta de la presentacion)
# --------------------------------------------------------------------------- #
C_PRIMARY = "#264653"
C_SECOND = "#2A9D8F"
C_ACCENT = "#E76F51"
C_LIGHT = "#E9C46A"
C_ORANGE = "#F4A261"
C_GREY = "#6C757D"
C_BG = "#FFFFFF"
C_SOFT = "#F2F5F6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#C9D2D4",
    "axes.labelcolor": C_PRIMARY,
    "text.color": C_PRIMARY,
    "xtick.color": C_GREY,
    "ytick.color": C_GREY,
    "font.size": 8,
})


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, bbox_inches="tight", facecolor=C_BG, pad_inches=0.02)
    plt.close(fig)
    print(f"  [ok] {path}")


def box(ax, x, y, w, h, label, sub=None, fc=C_SOFT, ec=C_PRIMARY, tc=C_PRIMARY,
        fs=8.5, lw=1.2, ls="-"):
    """Rectangulo redondeado con etiqueta (y subtitulo opcional)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls,
                                zorder=3))
    if sub:
        ax.text(x + w / 2, y + h * 0.63, label, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 1.4,
                color=tc, alpha=0.8, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=tc, zorder=4)


def arrow(ax, x1, y1, x2, y2, color=C_PRIMARY, lw=1.4, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10,
                                 linewidth=lw, color=color, linestyle=ls, zorder=2,
                                 shrinkA=0, shrinkB=0))


# --------------------------------------------------------------------------- #
#  01. Macro-arquitectura  (se muestra a 9.16 x 2.60 pulgadas)
# --------------------------------------------------------------------------- #
def fig_arquitectura() -> None:
    fig, ax = plt.subplots(figsize=(9.16, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    ax.axis("off")

    stages = [
        ("Entrada", "32x32x3", 0.60, C_PRIMARY, "#FFFFFF"),
        ("Stem", "Conv 4x4 s4\n+ LayerNorm", 0.82, C_SECOND, "#FFFFFF"),
        ("Etapa 1", "3 bloques\n64ch | 8x8", 1.55, C_SOFT, C_PRIMARY),
        ("Etapa 2", "3 bloques\n128ch | 4x4", 1.20, C_SOFT, C_PRIMARY),
        ("Etapa 3", "9 bloques\n256ch | 2x2", 0.92, C_SOFT, C_PRIMARY),
        ("Etapa 4", "3 bloques\n512ch | 1x1", 0.66, C_SOFT, C_PRIMARY),
        ("Cabeza", "LN -> GAP\n-> Linear(10)", 0.76, C_ACCENT, "#FFFFFF"),
    ]

    x = 0.16
    w = 1.18
    gap = 0.21
    ymid = 1.42
    for i, (name, sub, h, fc, tc) in enumerate(stages):
        y = ymid - h / 2
        box(ax, x, y, w, h, name, sub, fc=fc, ec=C_PRIMARY, tc=tc, fs=8.4)
        if i < len(stages) - 1:
            arrow(ax, x + w, ymid, x + w + gap, ymid)
            if name.startswith("Etapa"):
                # marca de transicion: la flecha cambia de color
                ax.plot([x + w + gap / 2, x + w + gap / 2], [ymid - 0.13, ymid + 0.13],
                        color=C_ORANGE, lw=2.0, zorder=4)
        x += w + gap

    ax.text(5.0, 2.40, "En cada transicion: la resolucion se divide entre 2 y los "
                       "canales se duplican",
            ha="center", fontsize=8.4, color=C_GREY, style="italic")
    ax.text(0.16, 0.10, "Formas de los tensores para CIFAR-10 (32x32)",
            ha="left", fontsize=7.4, color=C_GREY)
    save(fig, "01_arquitectura.png")


# --------------------------------------------------------------------------- #
#  02. Bloque ConvNeXt  (se muestra a 9.16 x 2.60 pulgadas)
# --------------------------------------------------------------------------- #
def fig_bloque() -> None:
    fig, ax = plt.subplots(figsize=(9.16, 2.60))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    ax.axis("off")

    steps = [
        ("Depthwise\nConv 7x7", "C filtros\nk=7, p=3", C_PRIMARY, "#FFFFFF"),
        ("LayerNorm", "por canal\n(no por batch)", C_SECOND, "#FFFFFF"),
        ("Linear\nC -> 4C", "expande\nlos canales", C_SOFT, C_PRIMARY),
        ("GELU", "activacion\nsuave", C_LIGHT, C_PRIMARY),
        ("Linear\n4C -> C", "proyecta\nlos canales", C_SOFT, C_PRIMARY),
        ("x gamma", "LayerScale\ng adaptable", C_ORANGE, C_PRIMARY),
    ]
    w, h, gap = 1.40, 0.78, 0.17
    x0 = 0.34
    y = 1.22
    ymid = y + h / 2
    for i, (t1, t2, fc, tc) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, t1, t2, fc=fc, ec=C_PRIMARY, tc=tc, fs=8.2)
        if i < len(steps) - 1:
            arrow(ax, x + w, ymid, x + w + gap, ymid)

    # nodo de entrada
    ax.add_patch(plt.Circle((x0 - 0.22, ymid), 0.10, facecolor=C_PRIMARY,
                            edgecolor=C_PRIMARY, zorder=4))
    ax.text(x0 - 0.22, ymid, "x", ha="center", va="center", fontsize=8.5, color="#FFFFFF",
            fontweight="bold", zorder=5)
    arrow(ax, x0 - 0.11, ymid, x0, ymid)

    # nodo de suma
    x_sum = x0 + 6 * (w + gap) - gap + 0.20
    ax.add_patch(plt.Circle((x_sum, ymid), 0.13, facecolor="#FFFFFF", edgecolor=C_ACCENT,
                            linewidth=2.0, zorder=4))
    ax.text(x_sum, ymid, "+", ha="center", va="center", fontsize=13, color=C_ACCENT,
            fontweight="bold", zorder=5)
    arrow(ax, x0 + 5 * (w + gap) + w, ymid, x_sum - 0.15, ymid)

    # conexion residual
    y_res = y - 0.38
    ax.plot([x0 - 0.22, x0 - 0.22], [ymid - 0.12, y_res], color=C_ACCENT, lw=1.6, zorder=2)
    ax.plot([x0 - 0.22, x_sum], [y_res, y_res], color=C_ACCENT, lw=1.6, zorder=2)
    arrow(ax, x_sum, y_res, x_sum, ymid - 0.15, color=C_ACCENT)
    ax.text((x0 + x_sum) / 2, y_res - 0.12, "conexion residual:   x_out = x + gamma * f(x)",
            ha="center", va="top", fontsize=8.2, color=C_ACCENT, fontweight="bold")

    # salida
    arrow(ax, x_sum + 0.15, ymid, 9.46, ymid)
    ax.text(9.52, ymid, "x_out", ha="left", va="center", fontsize=8.6, fontweight="bold",
            color=C_PRIMARY)

    ax.text(5.0, 2.36, "La unidad repetida 18 veces en ConvNeXt-Tiny",
            ha="center", fontsize=8.4, color=C_GREY, style="italic")
    ax.text(0.34, 0.08, "Mezcla espacial (7x7 profunda) + mezcla de canales (MLP) "
                        "con control fino del residuo (LayerScale).",
            ha="left", fontsize=7.8, color=C_PRIMARY)
    save(fig, "02_bloque.png")


# --------------------------------------------------------------------------- #
#  03. Cambios de diseno  (se muestra a 5.78 x 1.60 pulgadas)
# --------------------------------------------------------------------------- #
def fig_cambios() -> None:
    fig, ax = plt.subplots(figsize=(5.78, 1.60))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cambios = [
        ("Normalizacion", "BatchNorm", "LayerNorm"),
        ("Activacion", "ReLU", "GELU"),
        ("Mezcla\nespacial", "Conv 3x3", "DWConv 7x7"),
        ("Mezcla de\ncanales", "Conv densa", "MLP 4x")
    ]
    for i, (titulo, antes, despues) in enumerate(cambios):
        x = i + 0.06
        ax.text(x + 0.44, 0.92, titulo, ha="center", va="center", fontsize=8.0,
                fontweight="bold", color=C_PRIMARY, linespacing=1.15)
        ax.add_patch(FancyBboxPatch((x + 0.06, 0.50), 0.76, 0.26,
                                    boxstyle="round,pad=0.01,rounding_size=0.05",
                                    facecolor="#EFEFEF", edgecolor=C_GREY, linewidth=1.0))
        ax.text(x + 0.44, 0.63, antes, ha="center", va="center", fontsize=7.4, color=C_GREY)
        arrow(ax, x + 0.44, 0.47, x + 0.44, 0.33, color=C_ACCENT, lw=1.4)
        ax.add_patch(FancyBboxPatch((x + 0.06, 0.06), 0.76, 0.26,
                                    boxstyle="round,pad=0.01,rounding_size=0.05",
                                    facecolor="#E3F2EF", edgecolor=C_SECOND, linewidth=1.3))
        ax.text(x + 0.44, 0.19, despues, ha="center", va="center", fontsize=7.6,
                fontweight="bold", color=C_PRIMARY)
        if i < 3:
            ax.plot([x + 0.90, x + 0.98], [0.19, 0.19], color="#D8E0E2", lw=1.0)
    save(fig, "03_cambios.png")


# --------------------------------------------------------------------------- #
#  04. Como funciona la convolucion depthwise 7x7
# --------------------------------------------------------------------------- #
def fig_depthwise() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.2))
    rng = np.random.default_rng(3)

    ax = axes[0]
    ax.axis("off")
    ax.set_title("(a) mapa de caracteristicas\n(1 canal; C = 64 en la red)", fontsize=8,
                 fontweight="bold", color=C_PRIMARY, pad=5)
    ax.imshow(rng.random((5, 5)), cmap="Blues", vmin=0, vmax=1)
    ax.add_patch(Rectangle((1, 1), 3, 3, fill=False, edgecolor=C_ACCENT, linewidth=2.0))

    ax = axes[1]
    ax.axis("off")
    ax.set_title("(b) un filtro 7x7\npor cada canal", fontsize=8, fontweight="bold",
                 color=C_PRIMARY, pad=5)
    ax.imshow(rng.random((7, 7)), cmap="Oranges", vmin=0, vmax=1)
    ax.text(3, 3, "K", ha="center", va="center", fontsize=11, color=C_PRIMARY,
            fontweight="bold")

    ax = axes[2]
    ax.axis("off")
    ax.set_title("(c) salida\n(1x1 en el kernel: no mezcla canales)", fontsize=8,
                 fontweight="bold", color=C_PRIMARY, pad=5)
    ax.imshow(rng.random((3, 3)), cmap="Greens", vmin=0, vmax=1)

    fig.suptitle("Convolucion depthwise 7x7: mezcla espacial con solo C^2 parametros",
                 fontsize=8.8, fontweight="bold", color=C_PRIMARY, y=1.03)
    fig.tight_layout()
    save(fig, "04_depthwise.png")


# --------------------------------------------------------------------------- #
#  05. Pipeline de datos y entrenamiento  (se muestra a 9.16 x 2.35 pulgadas)
# --------------------------------------------------------------------------- #
def fig_pipeline() -> None:
    # protocolo real: se lee de results/ para que la figura no se desincronice
    ep, imgs, mins = 12, "20 000", "2 h 29 min"
    s = RESULTS / "convnext_cifar" / "summary.json"
    if s.exists():
        d = json.loads(s.read_text())
        ep = d.get("epochs", ep)
        imgs = f"{d.get('train_size', 20000):,}".replace(",", " ")
        t = d.get("total_time_s", 0)
        mins = (f"{int(t // 3600)} h {int(t % 3600 // 60):02d} min" if t >= 3600
                else f"{round(t / 60)} min")

    fig, ax = plt.subplots(figsize=(9.16, 2.30))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.3)
    ax.axis("off")

    pasos = [
        ("CIFAR-10", "50 000 train\n10 000 test", C_PRIMARY, "#FFFFFF"),
        ("División", f"{imgs} train\n5 000 validación", C_SOFT, C_PRIMARY),
        ("Augmentación", "recorte + volteo\n+ RandAugment", C_SOFT, C_PRIMARY),
        ("Batches", "128 imágenes\nshuffle", C_SOFT, C_PRIMARY),
        ("Entrenamiento", f"AdamW + coseno\n{ep} épocas · {mins}", C_SECOND, "#FFFFFF"),
        ("Evaluación", "matriz de confusión\nGrad-CAM", C_ACCENT, "#FFFFFF"),
    ]
    w, gap = 1.42, 0.31
    x = 0.06
    for i, (t1, t2, fc, tc) in enumerate(pasos):
        fs = 7.8 if i in (4, 5) else 8.4      # cuadros con mas texto
        box(ax, x, 0.78, w, 0.92, t1, t2, fc=fc, ec=C_PRIMARY, tc=tc, fs=fs)
        if i < len(pasos) - 1:
            arrow(ax, x + w, 1.24, x + w + gap, 1.24)
        x += w + gap

    ax.text(5.0, 2.05, "Pipeline de la implementación", ha="center", fontsize=8.4,
            color=C_GREY, style="italic")
    ax.text(0.06, 0.30, f"PROTOCOLO REAL:  {imgs} imágenes de entrenamiento  ·  {ep} épocas  ·  "
                        f"{mins} en CPU compartida  ·  batch 128",
            ha="left", fontsize=7.6, fontweight="bold", color=C_PRIMARY)
    ax.text(0.06, 0.08, "CIFAR-10 en lugar de MNIST (vetado en la enunciación). "
                        "El test (10 000) queda intacto para la evaluación final.",
            ha="left", fontsize=7.2, color=C_GREY)
    save(fig, "05_pipeline.png")


# --------------------------------------------------------------------------- #
#  06. Curvas de entrenamiento  (se muestra a 6.05 x 2.15 pulgadas)
# --------------------------------------------------------------------------- #
def _load_history(name: str):
    path = RESULTS / name / "history.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def fig_curvas() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.05, 2.15))

    h1 = _load_history("convnext_cifar")
    h2 = _load_history("cnn_block_cifar")
    # el control solo se incluye si completo al menos 4 epocas
    control_ok = bool(h2 and len(h2.get("val_acc", [])) >= 4)

    if h1 is None or not h1.get("train_loss"):
        for ax in axes:
            ax.axis("off")
            ax.text(0.5, 0.5, "sin datos", ha="center", va="center", color=C_GREY, fontsize=9)
        save(fig, "06_curvas.png")
        return

    ep = np.arange(1, len(h1["train_loss"]) + 1)

    # --- panel 1: perdida ---------------------------------------------------- #
    ax = axes[0]
    ax.plot(ep, h1["train_loss"], "o-", color=C_SECOND, lw=1.8, ms=3.5, label="entrenamiento")
    ax.plot(ep, h1["val_loss"], "s--", color=C_ACCENT, lw=1.8, ms=3.5, label="validación")
    if control_ok:
        ep2 = np.arange(1, len(h2["val_loss"]) + 1)
        ax.plot(ep2, h2["val_loss"], "^:", color=C_ORANGE, lw=1.5, ms=3.5, label="control")
    ax.set_title("Pérdida (cross entropy)", fontsize=8.4, fontweight="bold", color=C_PRIMARY)
    ax.set_xlabel("época", fontsize=7.5)
    ax.set_ylabel("pérdida", fontsize=7.5)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(fontsize=6.6, frameon=False)
    ax.tick_params(labelsize=7)

    # --- panel 2: exactitud -------------------------------------------------- #
    ax = axes[1]
    ax.plot(ep, h1["train_acc"], "o-", color=C_SECOND, lw=1.8, ms=3.5, label="entrenamiento")
    ax.plot(ep, h1["val_acc"], "s--", color=C_ACCENT, lw=1.8, ms=3.5, label="validación")
    if control_ok:
        ep2 = np.arange(1, len(h2["val_acc"]) + 1)
        ax.plot(ep2, h2["val_acc"], "^:", color=C_ORANGE, lw=1.5, ms=3.5, label="control")
    ax.axhline(54.5, color=C_GREY, lw=0.9, ls="-.", alpha=0.8)
    ax.text(ep[-1], 55.5, "test 54,5 %", fontsize=6.4, color=C_GREY, ha="right")
    ax.set_title("Exactitud (%)", fontsize=8.4, fontweight="bold", color=C_PRIMARY)
    ax.set_xlabel("época", fontsize=7.5)
    ax.set_ylabel("exactitud", fontsize=7.5)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(fontsize=6.6, frameon=False, loc="lower right")
    ax.tick_params(labelsize=7)

    fig.suptitle("Curvas de entrenamiento de ConvNeXt en CIFAR-10", fontsize=8.8,
                 fontweight="bold", color=C_PRIMARY, y=1.02)
    fig.tight_layout()
    save(fig, "06_curvas.png")


# --------------------------------------------------------------------------- #
#  07. Matriz de confusion  (se muestra a 3.55 x 3.05 pulgadas)
# --------------------------------------------------------------------------- #
def fig_confusion() -> None:
    path = RESULTS / "evaluation.json"
    if not path.exists():
        fig, ax = plt.subplots(figsize=(3.55, 3.05))
        ax.axis("off")
        ax.text(0.5, 0.5, "sin datos", ha="center", color=C_GREY, fontsize=10)
        save(fig, "07_confusion.png")
        return

    ev = json.loads(path.read_text())
    cm = np.array(ev["confusion_matrix"], dtype=float)
    cm_n = cm / cm.sum(axis=1, keepdims=True)
    classes = ev["per_class"]["classes"]

    fig, ax = plt.subplots(figsize=(3.55, 3.05))
    im = ax.imshow(cm_n, cmap="BuGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=6.4)
    ax.set_yticklabels(classes, fontsize=6.4)
    ax.set_xlabel("clase predicha", fontsize=7)
    ax.set_ylabel("clase real", fontsize=7)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = cm_n[i, j]
            ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=6.2,
                    color="#FFFFFF" if v > 0.5 else C_PRIMARY,
                    fontweight="bold" if i == j else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045)
    cbar.ax.tick_params(labelsize=6)
    ax.set_title(f"Matriz de confusion normalizada  |  test acc = {ev['accuracy']:.1f}%",
                 fontsize=8, fontweight="bold", color=C_PRIMARY, pad=6)
    fig.tight_layout()
    save(fig, "07_confusion.png")


# --------------------------------------------------------------------------- #
#  08. Metricas por clase  (se muestra a 5.40 x 2.90 pulgadas)
# --------------------------------------------------------------------------- #
def fig_clases() -> None:
    path = RESULTS / "evaluation.json"
    if not path.exists():
        fig, ax = plt.subplots(figsize=(5.40, 2.90))
        ax.axis("off")
        ax.text(0.5, 0.5, "sin datos", ha="center", color=C_GREY, fontsize=10)
        save(fig, "08_clases.png")
        return

    ev = json.loads(path.read_text())
    pc = ev["per_class"]
    classes = pc["classes"]
    x = np.arange(len(classes))
    w = 0.27

    fig, ax = plt.subplots(figsize=(5.40, 2.90))
    ax.bar(x - w, pc["precision"], w, label="precision", color=C_SECOND)
    ax.bar(x, pc["recall"], w, label="recall", color=C_LIGHT)
    ax.bar(x + w, pc["f1"], w, label="F1", color=C_ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("%", fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    ax.set_title(f"Metricas por clase  |  macro-F1 = {ev['macro_f1']:.1f}%",
                 fontsize=8.6, fontweight="bold", color=C_PRIMARY, pad=6)
    fig.tight_layout()
    save(fig, "08_clases.png")


# --------------------------------------------------------------------------- #
#  10. Comparativa ConvNeXt vs CNN clasica  (se muestra a 5.60 x 1.70 pulgadas)
# --------------------------------------------------------------------------- #
def fig_comparativa() -> None:
    from model import build_model, count_parameters, estimate_macs

    specs = [("convnext_cifar", "ConvNeXt"), ("cnn_block_cifar", "Control CNN")]
    params, macs = [], []
    for name, _ in specs:
        m = build_model(name, num_classes=10)
        params.append(count_parameters(m) / 1e6)
        macs.append(estimate_macs(m, 32) / 1e9)

    # Comparacion justa: ultima epoca completada por los dos modelos
    # (misma tasa de aprendizaje, mismos datos, mismo protocolo).
    h1 = _load_history("convnext_cifar")
    h2 = _load_history("cnn_block_cifar")
    n_common, accs = 0, [np.nan, np.nan]
    if h1 and h2 and h1.get("val_acc") and h2.get("val_acc"):
        n_common = min(len(h1["val_acc"]), len(h2["val_acc"]))
        accs = [h1["val_acc"][n_common - 1], h2["val_acc"][n_common - 1]]
    else:
        for k, name in enumerate(["convnext_cifar", "cnn_block_cifar"]):
            p = RESULTS / name / "summary.json"
            if p.exists():
                accs[k] = json.loads(p.read_text())["test_acc"]

    fig, axes = plt.subplots(1, 3, figsize=(5.60, 1.70))
    labels = [lbl for _, lbl in specs]
    colors = [C_SECOND, C_ORANGE]

    ax = axes[0]
    vals = [a if not np.isnan(a) else 0 for a in accs]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                f"{a:.1f}%" if not np.isnan(a) else "n/d", ha="center", fontsize=7.5,
                fontweight="bold", color=C_PRIMARY)
    ax.set_ylim(0, 100)
    ax.set_ylabel("exactitud (%)", fontsize=7)
    titulo = f"Exactitud de validacion\n(epoca {n_common})" if n_common else "Exactitud"
    ax.set_title(titulo, fontsize=7.6, fontweight="bold", color=C_PRIMARY)

    ax = axes[1]
    bars = ax.bar(labels, params, color=colors, width=0.55)
    for b, v in zip(bars, params):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{v:.1f}M",
                ha="center", fontsize=7.5, fontweight="bold", color=C_PRIMARY)
    ax.set_ylim(0, max(params) * 1.25)
    ax.set_ylabel("parametros (M)", fontsize=7)
    ax.set_title("Parametros", fontsize=8, fontweight="bold", color=C_PRIMARY)

    ax = axes[2]
    bars = ax.bar(labels, macs, color=colors, width=0.55)
    for b, v in zip(bars, macs):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{v*1000:.0f}M",
                ha="center", fontsize=7.5, fontweight="bold", color=C_PRIMARY)
    ax.set_ylim(0, max(macs) * 1.25)
    ax.set_ylabel("MACs por imagen (M)", fontsize=7)
    ax.set_title("Costo computacional", fontsize=8, fontweight="bold", color=C_PRIMARY)

    for ax in axes:
        ax.tick_params(labelsize=6.8)
        ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    save(fig, "10_comparativa.png")


# --------------------------------------------------------------------------- #
def main() -> None:
    print("Generando figuras...")
    fig_arquitectura()
    fig_bloque()
    fig_cambios()
    fig_depthwise()
    fig_pipeline()
    fig_curvas()
    fig_confusion()
    fig_clases()
    fig_comparativa()
    print("Listo.")


if __name__ == "__main__":
    main()
