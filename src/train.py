"""
Entrenamiento de ConvNeXt (y de la CNN de referencia) sobre CIFAR-10.

Receta de entrenamiento (siguiendo el paper y la practica estandar de ConvNeXt):
  - Optimizador AdamW (beta2=0.999, eps=1e-8), weight decay 0.05
  - Cosine annealing con warmup
  - Label smoothing 0.1 + Mixup/CutMix
  - Stochastic depth (drop path) lineal a lo largo de la red
  - LayerScale (gamma) inicializado en 1e-6
  - Gradient clipping 1.0

Uso:
    python src/train.py --model convnext_cifar --epochs 30 --out results/convnext_cifar
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import MixupCutmix, SoftTargetCrossEntropy, get_cifar10_loaders  # noqa: E402
from model import build_model, count_parameters, estimate_macs  # noqa: E402
from utils import (AverageMeter, accuracy, ensure_dir, human_time, save_json,  # noqa: E402
                   set_seed)


# --------------------------------------------------------------------------- #
#  Parser
# --------------------------------------------------------------------------- #
def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Entrenamiento ConvNeXt sobre CIFAR-10")
    p.add_argument("--model", default="convnext_cifar",
                   help="convnext_cifar | convnext_cifar_small | cnn_baseline | convnext_tiny ...")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--test-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-3, help="lr de AdamW (paper: 4e-3)")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--warmup-frac", type=float, default=None,
                   help="warmup como fraccion del total de epocas (tiene prioridad "
                        "sobre --warmup-epochs)")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--mixup", type=float, default=0.2)
    p.add_argument("--cutmix", type=float, default=1.0)
    p.add_argument("--mixup-prob", type=float, default=0.5)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--layer-scale-init", type=float, default=1e-6)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--train-subset", type=int, default=None,
                   help="Numero de imagenes de entrenamiento (None = 45000)")
    p.add_argument("--test-subset", type=int, default=None)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=4, help="hilos de CPU para torch")
    p.add_argument("--aug", default="full", choices=["full", "light"],
                   help="fuerza de la augmentacion durante el entrenamiento")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results/convnext_cifar")
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", default=None,
                   help="checkpoint para continuar el entrenamiento (fine-tuning)")
    return p


# --------------------------------------------------------------------------- #
#  Entrenamiento
# --------------------------------------------------------------------------- #
def adjust_learning_rate(optimizer, global_step: int, args, iters_per_epoch: int):
    """Cosine annealing con warmup lineal (por iteracion).

    global_step es el numero de iteracion global (epoca * iters + iteracion),
    de modo que la tasa de aprendizaje cambia de forma continua dentro de cada
    epoca y no solo al cambiar de epoca.
    """
    if args.warmup_frac is not None:
        warmup_epochs = args.warmup_frac * args.epochs
    else:
        warmup_epochs = args.warmup_epochs
    warmup_iters = warmup_epochs * iters_per_epoch
    total_iters = args.epochs * iters_per_epoch
    it = global_step
    if it < warmup_iters:
        lr = args.lr * (it + 1) / max(warmup_iters, 1)
    else:
        t = (it - warmup_iters) / max(total_iters - warmup_iters, 1)
        lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * t))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def build_optimizer(model: nn.Module, args):
    """AdamW sin decaimiento para biases, normalizaciones y gamma (LayerScale)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".gamma"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device) -> tuple[float, float]:
    """Devuelve (accuracy %, loss)."""
    model.eval()
    acc_m, loss_m = AverageMeter(), AverageMeter()
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        acc_m.update(accuracy(logits, y), x.size(0))
        loss_m.update(loss.item(), x.size(0))
    return acc_m.avg, loss_m.avg


def train(args) -> dict:
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    out_dir = ensure_dir(args.out)

    # ---- datos ---------------------------------------------------------- #
    train_loader, val_loader, test_loader, classes = get_cifar10_loaders(
        root=args.data_root, batch_size=args.batch_size,
        test_batch_size=args.test_batch_size, workers=args.workers,
        train_subset=args.train_subset, test_subset=args.test_subset,
        val_size=args.val_size, seed=args.seed, aug=args.aug,
    )

    # ---- modelo --------------------------------------------------------- #
    model = build_model(
        args.model, num_classes=len(classes),
        drop_path_rate=args.drop_path, layer_scale_init=args.layer_scale_init,
    ).to(device)
    n_params = count_parameters(model)
    macs = estimate_macs(model, input_size=32)

    optimizer = build_optimizer(model, args)
    mixup_fn = MixupCutmix(args.mixup, args.cutmix, args.mixup_prob,
                           num_classes=len(classes))
    soft_ce = SoftTargetCrossEntropy()
    hard_ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # ---- Continuacion de un entrenamiento previo (fine-tuning) ------------- #
    start_epoch = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "test_acc": [], "lr": [], "epoch_time": []}
    prev_time = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        prev_hist = out_dir / "history.json"
        if prev_hist.exists():
            try:
                old = json.loads(prev_hist.read_text())
                for k in history:
                    history[k] = list(old.get(k, []))
            except Exception:
                pass
        prev_sum = out_dir / "summary.json"
        if prev_sum.exists():
            try:
                prev_time = float(json.loads(prev_sum.read_text()).get("total_time_s", 0.0))
            except Exception:
                prev_time = 0.0
        print(f"Continuando desde {args.resume} (epoca {start_epoch + 1})")

    # ---- registro ------------------------------------------------------- #
    best_val_acc, best_epoch = 0.0, -1
    if args.resume and history["val_acc"]:
        best_val_acc = max(history["val_acc"])
        best_epoch = history["val_acc"].index(best_val_acc)
    print(f"\n=== {args.model} | params {n_params/1e6:.2f}M | {macs/1e9:.3f} GMACs "
          f"| device {device} ===")
    print(f"train: {len(train_loader.dataset)} | val: {len(val_loader.dataset)} | "
          f"test: {len(test_loader.dataset)}\n")

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        loss_m, acc_m = AverageMeter(), AverageMeter()
        iters = len(train_loader)

        for it, (x, y) in enumerate(train_loader):
            lr = adjust_learning_rate(optimizer, epoch * iters + it, args, iters)
            x, y = x.to(device), y.to(device)

            if args.mixup_prob > 0.0:
                x_aug, y_a, y_b, lam = mixup_fn(x, y)
                logits = model(x_aug)
                loss = lam * soft_ce(logits, y_a) + (1 - lam) * soft_ce(logits, y_b)
            else:
                # Sin mezcla: cross entropy con label smoothing (0.1)
                logits = model(x)
                loss = hard_ce(logits, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()

            loss_m.update(loss.item(), x.size(0))
            # accuracy sobre el objetivo "duro" original
            with torch.no_grad():
                acc_m.update((logits.argmax(1) == y).float().mean().item() * 100.0, x.size(0))

        val_acc, val_loss = evaluate(model, val_loader, device)
        epoch_time = time.time() - t0

        history["train_loss"].append(loss_m.avg)
        history["train_acc"].append(acc_m.avg)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr)
        history["epoch_time"].append(epoch_time)

        star = ""
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_acc": val_acc, "args": vars(args)},
                       out_dir / "best.pth")
            star = "  * best"
        # Se guarda el historial en cada epoca para poder monitorizar sin esperar al final
        save_json(out_dir / "history.json", history)
        print(f"ep {epoch+1:3d}/{args.epochs} | lr {lr:.2e} | "
              f"train loss {loss_m.avg:.3f} acc {acc_m.avg:5.2f}% | "
              f"val loss {val_loss:.3f} acc {val_acc:5.2f}% | "
              f"{human_time(epoch_time)}{star}")

    total_time = time.time() - t_start + prev_time

    # ---- evaluacion final con el mejor checkpoint ----------------------- #
    ckpt = torch.load(out_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_acc, test_loss = evaluate(model, test_loader, device)
    history["test_acc"].append(test_acc)

    summary = {
        "model": args.model,
        "params_M": n_params / 1e6,
        "gmacs_G": macs / 1e9,
        "epochs": args.epochs,
        "best_epoch": best_epoch + 1,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "total_time_s": total_time,
        "train_size": len(train_loader.dataset),
        "test_size": len(test_loader.dataset),
        "hyperparams": vars(args),
    }
    save_json(out_dir / "history.json", history)
    save_json(out_dir / "summary.json", summary)
    torch.save({"model": model.state_dict(), "epoch": best_epoch,
                "val_acc": best_val_acc, "args": vars(args)}, out_dir / "final_best.pth")

    print(f"\n== MEJOR val acc: {best_val_acc:.2f}% (epoca {best_epoch+1}) | "
          f"TEST acc: {test_acc:.2f}% | tiempo {human_time(total_time)} ==")
    return summary


def main() -> None:
    args = get_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
