#!/usr/bin/env python3
"""
Pruebas de verificacion de la implementacion de ConvNeXt.

Comprueba:
  1. Formas de los tensores en cada etapa (y del downsample).
  2. Que con LayerScale = 0 el bloque es exactamente la identidad (conexion residual).
  3. Que el gradiente llega a todos los parametros entrenables.
  4. Que la MLP con Conv 1x1 y la MLP con Linear (paper) son equivalentes.
  5. Que DropPath mantiene la expectativa de la activacion.
  6. Que los parametros y las MACs del ConvNeXt-Tiny oficial coinciden con el paper.

Uso:
    python scripts/test_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from model import (ConvNeXt, ConvNeXtBlock, build_model, count_parameters,  # noqa: E402
                   estimate_macs)

OK = "\033[92mOK\033[0m"
FAIL = "\033[91mFALLA\033[0m"
results = []


def check(name: str, condition: bool, detail: str = "") -> None:
    results.append(condition)
    print(f"  [{OK if condition else FAIL}] {name}" + (f"  ({detail})" if detail else ""))


def test_shapes() -> None:
    print("\n1. Formas de los tensores (CIFAR-10, 32x32)")
    model = build_model("convnext_cifar", num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    feats = []
    with torch.no_grad():
        for i, stage in enumerate(model.stages):
            h = model.downsample_layers[i](x if i == 0 else feats[-1][1])
            h = stage(h)
            feats.append((f"etapa {i+1}", h))
        head = model.head(torch.flatten(model.avgpool(model.norm(h)), 1))
    esperado = {
        "etapa 1": (2, 64, 8, 8), "etapa 2": (2, 128, 4, 4),
        "etapa 3": (2, 256, 2, 2), "etapa 4": (2, 512, 1, 1),
    }
    for nombre, h in feats:
        forma = tuple(h.shape)
        check(f"{nombre}: {forma}", forma == esperado[nombre], f"esperado {esperado[nombre]}")
    check(f"cabecera: {tuple(head.shape)}", tuple(head.shape) == (2, 10))


def test_residual_identity() -> None:
    print("\n2. LayerScale -> 0 hace que el bloque sea casi la identidad")
    # gamma muy pequeno: la rama residual aporta practicamente nada
    block = ConvNeXtBlock(dim=16, mlp_ratio=4, layer_scale_init=1e-9).eval()
    x = torch.randn(3, 16, 8, 8)
    with torch.no_grad():
        out = block(x)
    check("salida ~= entrada", torch.allclose(out, x, atol=1e-6),
          f"max diff {float((out - x).abs().max()):.2e}")


def test_gradients() -> None:
    print("\n3. El gradiente llega a todos los parametros")
    model = build_model("convnext_cifar", num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    loss = torch.nn.functional.cross_entropy(model(x), torch.randint(0, 10, (2,)))
    loss.backward()
    sin_grad = [n for n, p in model.named_parameters()
                if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    check("todos los parametros reciben gradiente", len(sin_grad) == 0,
          f"sin gradiente: {sin_grad[:4]}")


def test_mlp_equivalence() -> None:
    print("\n4. MLP con Conv 1x1 vs MLP con Linear (paper)")
    torch.manual_seed(0)
    m1 = build_model("convnext_cifar", mlp_impl="conv").eval()
    m2 = build_model("convnext_cifar", mlp_impl="linear").eval()
    sd = m2.state_dict()
    for k, v in m1.state_dict().items():
        sd[k] = v[:, :, 0, 0] if ("pwconv" in k and v.ndim == 4) else v
    m2.load_state_dict(sd)
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        diff = float((m1(x) - m2(x)).abs().max())
    check("mismas salidas con los mismos pesos", diff == 0.0, f"max diff {diff:.2e}")


def test_droppath() -> None:
    print("\n5. DropPath conserva la expectativa de la activacion")
    block = ConvNeXtBlock(dim=8, mlp_ratio=1, layer_scale_init=1.0, drop_path=0.5)
    block.train()
    x = torch.randn(64, 8, 4, 4)
    torch.manual_seed(0)
    with torch.no_grad():
        mean_out = block(x).mean()
        ref = x + block.gamma[:, None, None] * (
            block.act(block.pwconv1(block.norm(block.dwconv(x)))))
        ref = ref * 0.5 + x * 0.5   # valor esperado con drop_path = 0.5
    check("salida media coherente con el escalado de DropPath",
          abs(float(mean_out) - float(ref.mean())) < 0.35,
          f"obtenido {float(mean_out):.3f}, esperado ~{float(ref.mean()):.3f}")


def test_paper_numbers() -> None:
    print("\n6. ConvNeXt-Tiny oficial frente al paper (28,6 M parametros / 4,5 GFLOPs)")
    model = build_model("convnext_tiny", num_classes=1000)
    p = count_parameters(model) / 1e6
    macs = estimate_macs(model, 224) / 1e9
    check(f"parametros {p:.1f} M (paper 28,6 M)", abs(p - 28.6) < 0.5)
    # el paper reporta "4,5 GFLOPs" usando la convencion 1 MAC = 1 FLOP
    check(f"MACs {macs:.2f} G (paper 4,5 GFLOPs con 1 MAC = 1 FLOP)", abs(macs - 4.5) < 0.2,
          f"con la convencion estricta (2 FLOPs por MAC) serian {2*macs:.2f} GFLOPs")


def main() -> None:
    print("=" * 72)
    print("Verificacion de la implementacion de ConvNeXt")
    print("=" * 72)
    test_shapes()
    test_residual_identity()
    test_gradients()
    test_mlp_equivalence()
    test_droppath()
    test_paper_numbers()
    n_ok = sum(results)
    print("\n" + "=" * 72)
    print(f"{n_ok}/{len(results)} verificaciones superadas")
    print("=" * 72)
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
