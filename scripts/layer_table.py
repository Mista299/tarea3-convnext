#!/usr/bin/env python3
"""
Genera la tabla "capa por capa" (Punto 1 de la tarea) con formas y parametros
exactos del modelo implementado, a partir del propio modelo.

Uso:
    python scripts/layer_table.py --model convnext_cifar
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from model import build_model, count_parameters  # noqa: E402


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def fmt(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="convnext_cifar")
    args = p.parse_args()

    model = build_model(args.model, num_classes=10)
    model.eval()

    total = count_parameters(model)
    print(f"\n=== {args.model} | total {fmt(total)} parametros "
          f"({total/1e6:.2f} M) ===\n")

    rows = []

    # ---- Stem ------------------------------------------------------------- #
    stem_conv = model.downsample_layers[0][0]
    stem_ln = model.downsample_layers[0][1]
    rows.append(("Stem: patchify Conv 4x4 s4", "3x32x32 -> 64x8x8",
                 n_params(stem_conv), "Divide la imagen en parches de 4x4 (stride 4)"))
    rows.append(("Stem: LayerNorm", "64x8x8 -> 64x8x8",
                 n_params(stem_ln), "Normaliza cada posicion por sus canales"))

    # ---- Etapas ----------------------------------------------------------- #
    stage_info = [
        ("Etapa 1", 0, "64x8x8"),
        ("Etapa 2", 1, "128x4x4"),
        ("Etapa 3", 2, "256x2x2"),
        ("Etapa 4", 3, "512x1x1"),
    ]
    for name, idx, shape in stage_info:
        blocks = model.stages[idx]
        first = blocks[0]
        rows.append((f"{name}: downsample (LN + Conv 2x2 s2)" if idx > 0 else f"{name}",
                     shape, n_params(model.downsample_layers[idx]),
                     "Reduce la resolucion a la mitad y duplica los canales"
                     if idx > 0 else "Resolucion y canales de la etapa"))
        dw = n_params(first.dwconv)
        ln = n_params(first.norm)
        mlp = n_params(first.pwconv1) + n_params(first.pwconv2)
        gamma = first.gamma.numel() if first.gamma is not None else 0
        rows.append((f"  {name}: Depthwise Conv 7x7 (groups=C)", shape, dw,
                     "Mezcla espacial: cada canal se procesa por separado"))
        rows.append((f"  {name}: LayerNorm", shape, ln,
                     "Normaliza por canal (estable con batch pequeno)"))
        rows.append((f"  {name}: MLP (Linear 4x + GELU + Linear)", shape, mlp,
                     "Mezcla de canales, igual que la MLP del Transformer"))
        rows.append((f"  {name}: LayerScale (gamma)", shape, gamma,
                     "Escala la rama residual (init 1e-6)"))
        rows.append((f"  {name}: conexion residual", shape, 0,
                     "Suma x + gamma*f(x): flujo de gradiente estable"))

    # ---- Cabeza ----------------------------------------------------------- #
    head = n_params(model.norm) + n_params(model.head)
    rows.append(("Cabeza: LayerNorm + GAP + Linear(512->10)", "512x1x1 -> 10", head,
                 "Pooling global y clasificador lineal"))

    # ---- Impresion -------------------------------------------------------- #
    print(f"{'Capa / operador':<52}{'Forma':<22}{'Params':>12}")
    print("-" * 86)
    for name, shape, n, why in rows:
        print(f"{name:<52}{shape:<22}{fmt(n):>12}")
    print("-" * 86)
    print(f"{'TOTAL':<52}{'':<22}{fmt(total):>12}\n")

    print("Detalle por etapa (suma de bloques):")
    for name, idx, shape in stage_info:
        blocks = model.stages[idx]
        print(f"  {name}: {len(blocks)} bloques, {fmt(n_params(blocks))} parametros, "
              f"forma de salida {shape}")
    print(f"  Total: {fmt(total)} parametros")

    # ---- Version oficial (ImageNet 224) ----------------------------------- #
    print("\nEquivalente oficial (ImageNet, 224x224):")
    for name in ["convnext_tiny", "convnext_base"]:
        m = build_model(name, num_classes=1000)
        from model import estimate_macs
        macs = estimate_macs(m, 224)
        print(f"  {name}: {count_parameters(m)/1e6:.1f} M parametros, "
              f"{macs/1e9:.2f} GMACs ({2*macs/1e9:.1f} GFLOPs)")


if __name__ == "__main__":
    main()
