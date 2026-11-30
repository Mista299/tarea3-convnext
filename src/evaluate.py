"""
Evaluacion funcional del modelo entrenado (Punto 2 de la tarea: "prueba funcional").

Calcula sobre el conjunto de prueba de CIFAR-10:
  - accuracy global
  - matriz de confusion
  - precision, recall y F1 por clase
  - predicciones sobre una muestra de imagenes (rejilla visual)
Guarda los resultados en JSON y las figuras en ./figures.

Uso:
    python src/evaluate.py --run results/convnext_cifar --model convnext_cifar
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import CIFAR10_CLASSES, get_cifar10_loaders  # noqa: E402
from model import build_model  # noqa: E402
from utils import accuracy, ensure_dir, save_json, set_seed  # noqa: E402

FIG_DIR = Path("figures")


# --------------------------------------------------------------------------- #
def confusion_matrix(preds: np.ndarray, targets: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(targets, preds):
        cm[t, p] += 1
    return cm


def per_class_metrics(cm: np.ndarray) -> dict:
    """Precision, recall y F1 por clase a partir de la matriz de confusion."""
    n = cm.shape[0]
    precision, recall, f1, support = [], [], [], []
    for i in range(n):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() > 0 else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() > 0 else 0.0
        f = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        precision.append(prec * 100)
        recall.append(rec * 100)
        f1.append(f * 100)
        support.append(int(cm[i, :].sum()))
    return {
        "classes": CIFAR10_CLASSES[:n],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "macro_f1": float(np.mean(f1)),
    }


@torch.no_grad()
def predict_all(model: nn.Module, loader, device):
    """Devuelve (preds, targets, probabilidades, logits correctos)."""
    model.eval()
    all_preds, all_targets, all_probs, correct = [], [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(1)
        ok = (preds.cpu() == y)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.numpy())
        all_probs.append(probs.cpu().numpy())
        correct.append(ok.numpy())
    return (np.concatenate(all_preds), np.concatenate(all_targets),
            np.concatenate(all_probs), np.concatenate(correct))


def evaluate_run(model_name: str, ckpt_path: Path, args) -> dict:
    device = torch.device("cpu")
    set_seed(args.seed)

    train_loader, val_loader, test_loader, classes = get_cifar10_loaders(
        root=args.data_root, batch_size=256, test_batch_size=512, workers=args.workers,
        train_subset=100, test_subset=args.test_subset, val_size=100, seed=args.seed,
        download=False,
    )

    model = build_model(model_name, num_classes=len(classes)).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])

    preds, targets, probs, correct = predict_all(model, test_loader, device)
    cm = confusion_matrix(preds, targets, len(classes))
    metrics = per_class_metrics(cm)

    # Confusiones mas frecuentes (pares fuera de la diagonal)
    flat = np.argsort(-cm, axis=None)[:12]
    rows, cols = np.unravel_index(flat, cm.shape)
    top_conf = [
        {"true": CIFAR10_CLASSES[int(i)], "predicted": CIFAR10_CLASSES[int(j)],
         "count": int(cm[int(i), int(j)])}
        for i, j in zip(rows, cols)
        if cm[int(i), int(j)] > 0 and i != j
    ][:4]

    result = {
        "model": model_name,
        "checkpoint": str(ckpt_path),
        "n_test": int(len(targets)),
        "accuracy": float(correct.mean() * 100),
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics,
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_conf,
    }
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluacion funcional de ConvNeXt en CIFAR-10")
    p.add_argument("--run", default="results/convnext_cifar")
    p.add_argument("--model", default=None, help="nombre del modelo (por defecto, del checkpoint)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--test-subset", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/evaluation.json")
    args = p.parse_args()

    run_dir = Path(args.run)
    ckpt = run_dir / "final_best.pth"
    if not ckpt.exists():
        ckpt = run_dir / "best.pth"
    model_name = args.model
    if model_name is None:
        model_name = json.loads((run_dir / "summary.json").read_text())["model"]

    result = evaluate_run(model_name, ckpt, args)
    ensure_dir(Path(args.out).parent)
    save_json(args.out, result)

    print(f"Modelo      : {result['model']}")
    print(f"Accuracy    : {result['accuracy']:.2f}%  (macro-F1 {result['macro_f1']:.2f}%)")
    print(f"Imagenes    : {result['n_test']}")
    print("-" * 58)
    print(f"{'clase':<12}{'precision':>10}{'recall':>10}{'F1':>10}{'soporte':>10}")
    for i, c in enumerate(result["per_class"]["classes"]):
        print(f"{c:<12}{result['per_class']['precision'][i]:>10.1f}"
              f"{result['per_class']['recall'][i]:>10.1f}{result['per_class']['f1'][i]:>10.1f}"
              f"{result['per_class']['support'][i]:>10}")
    print("-" * 58)
    print("Confusiones mas frecuentes:")
    for c in result["top_confusions"]:
        print(f"  {c['true']:>10} -> {c['predicted']:<10} {c['count']} imagenes")


if __name__ == "__main__":
    main()
