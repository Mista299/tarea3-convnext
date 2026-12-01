"""
Demostracion funcional: carga el modelo entrenado y predice sobre una imagen suelta
(o sobre una imagen aleatoria del conjunto de prueba).

Uso:
    python src/demo.py --run results/convnext_cifar --image mi_foto.jpg
    python src/demo.py --run results/convnext_cifar          # imagen aleatoria de prueba
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import CIFAR10_MEAN, CIFAR10_STD, get_cifar10_loaders  # noqa: E402
from model import build_model  # noqa: E402


def load_model(model_name: str, run_dir: Path) -> torch.nn.Module:
    ckpt = run_dir / "final_best.pth"
    if not ckpt.exists():
        ckpt = run_dir / "best.pth"
    model = build_model(model_name, num_classes=10)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def preprocess(path: str) -> torch.Tensor:
    """Ajusta cualquier imagen a 32x32 y la normaliza como en el entrenamiento."""
    img = Image.open(path).convert("RGB").resize((32, 32), Image.BILINEAR)
    import numpy as np
    arr = np.asarray(img, dtype="float32") / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return (t - mean) / std


def main() -> None:
    p = argparse.ArgumentParser(description="Prediccion de ConvNeXt sobre una imagen")
    p.add_argument("--run", default="results/convnext_cifar")
    p.add_argument("--model", default=None)
    p.add_argument("--image", default=None, help="ruta a una imagen; si no, se toma una de prueba")
    p.add_argument("--data-root", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--index", type=int, default=None,
                   help="indice de la imagen de prueba (0-9999); si no, una al azar")
    args = p.parse_args()

    run_dir = Path(args.run)
    model_name = args.model
    if model_name is None:
        import json
        model_name = json.loads((run_dir / "summary.json").read_text())["model"]
    model = load_model(model_name, run_dir)

    # Los nombres de clase siempre se cargan (tambien en modo imagen)
    _, _, test_loader, classes = get_cifar10_loaders(
        root=args.data_root, batch_size=8, test_batch_size=8, workers=0,
        train_subset=8, val_size=8, download=False,
    )

    real = None
    if args.image:
        x = preprocess(args.image).unsqueeze(0)
        print(f"Imagen: {args.image}")
    else:
        # imagen concreta del conjunto de prueba (aleatoria si no se indica --index)
        _, _, test_loader, classes = get_cifar10_loaders(
            root=args.data_root, batch_size=1, test_batch_size=1, workers=0,
            train_subset=8, val_size=8, download=False,
        )
        idx = args.index if args.index is not None else random.Random(args.seed).randrange(10000)
        x, y = next(iter(torch.utils.data.Subset(test_loader.dataset, [idx])))
        x = x.unsqueeze(0)
        real = classes[int(y)]
        print(f"Imagen #{idx} del conjunto de prueba (clase real: {real})")

    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
    top = torch.topk(probs, 3)
    print("\nTop-3 predicciones:")
    for v, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  {classes[i]:<12} {v*100:5.1f} %")
    if real:
        pred = classes[int(top.indices[0])]
        print(f"\nResultado: {'CORRECTO' if pred == real else 'INCORRECTO'} "
              f"(real: {real}, predicho: {pred})")


if __name__ == "__main__":
    main()
