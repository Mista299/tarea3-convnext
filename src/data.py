"""
Pipeline de datos para CIFAR-10 (se usa CIFAR-10 y NO MNIST, que esta vetado en la tarea).

Incluye:
  - Carga de CIFAR-10 con torchvision (descarga automatica la primera vez).
  - Augmentacion de entrenamiento estilo ConvNeXt: RandomResizedCrop + flip +
    RandAugment + normalizacion; para test solo normalizacion.
  - Mixup / CutMix (regularizacion usada en el entrenamiento de ConvNeXt).
"""

from __future__ import annotations

import os
import pickle
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class CIFAR10Local(datasets.CIFAR10):
    """CIFAR-10 en formato oficial (cifar-10-batches-py) sin verificacion de MD5.

    Los archivos se descargan con `scripts/fetch_cifar10.py`, que usa un espejo
    rapido de Hugging Face y reescribe los lotes en el formato binario oficial
    (claves "data" y "labels"). Como los bytes difieren de los del servidor de
    Toronto, se anula el control de integridad de torchvision, pero se conserva
    toda la API (transformaciones, `classes`, `targets`).
    """

    def _check_integrity(self) -> bool:  # pragma: no cover - intencionado
        return True

    def _load_meta(self) -> None:  # pragma: no cover - intencionado
        """Carga batches.meta sin exigir el MD5 del archivo original."""
        path = os.path.join(self.root, self.base_folder, self.meta["filename"])
        if not os.path.exists(path):
            raise RuntimeError(f"Archivo de metadatos no encontrado: {path}")
        with open(path, "rb") as f:
            entry = pickle.load(f, encoding="latin1")
        self.classes = [e.decode("utf-8") for e in entry["label_names"]]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = [
    "avion", "automovil", "ave", "gato", "perro",
    "rana", "camion", "barco", "camioneta", "tractor",
]


def build_transforms(train: bool, aug: str = "full") -> transforms.Compose:
    """Transformaciones de train/test.

    aug="full"  : receta completa de ConvNeXt (crop + flip + RandAugment + RandomErasing).
    aug="light" : recorte + flip (para calendarios de entrenamiento cortos en CPU).
    """
    if train:
        steps = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        if aug == "full":
            steps += [
                transforms.RandAugment(num_ops=2, magnitude=9),
            ]
        steps += [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
        if aug == "full":
            steps += [transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), value="random")]
        return transforms.Compose(steps)
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_cifar10_loaders(
    root: str = "data",
    batch_size: int = 128,
    test_batch_size: int = 256,
    workers: int = 4,
    train_subset: int | None = None,
    test_subset: int | None = None,
    val_size: int = 5000,
    download: bool = True,
    seed: int = 42,
    aug: str = "full",
) -> Tuple[DataLoader, DataLoader, DataLoader, list]:
    """Devuelve (train_loader, val_loader, test_loader, clases).

    El conjunto de validacion se toma del propio train (10% por defecto) para
    seleccionar el mejor checkpoint; el test queda intacto para la evaluacion final.
    """
    train_tf = build_transforms(train=True, aug=aug)
    test_tf = build_transforms(train=False)

    full_train = CIFAR10Local(root=root, train=True, transform=train_tf, download=download)
    test_ds = CIFAR10Local(root=root, train=False, transform=test_tf, download=download)

    # ---- particion train / validacion -------------------------------------- #
    n = len(full_train)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    val_idx = perm[:val_size]
    train_idx = perm[val_size:]
    if train_subset is not None:
        train_idx = train_idx[:train_subset]
    if test_subset is not None and test_subset < len(test_ds):
        g2 = torch.Generator().manual_seed(seed + 1)
        test_idx = torch.randperm(len(test_ds), generator=g2)[:test_subset].tolist()
        test_ds = Subset(test_ds, test_idx)

    val_base = CIFAR10Local(root=root, train=True, transform=test_tf, download=False)
    train_ds = Subset(full_train, train_idx)
    val_ds = Subset(val_base, val_idx)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=workers,
        pin_memory=False, drop_last=True, persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=test_batch_size, shuffle=False, num_workers=workers,
        pin_memory=False, persistent_workers=workers > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=test_batch_size, shuffle=False, num_workers=workers,
        pin_memory=False, persistent_workers=workers > 0,
    )
    return train_loader, val_loader, test_loader, full_train.classes


class MixupCutmix:
    """Mezcla de ejemplos y parches: regularizacion estandar en ConvNeXt.

    Alterna aleatoriamente entre Mixup y CutMix para cada batch.
    """

    def __init__(self, mixup_alpha: float = 0.2, cutmix_alpha: float = 1.0,
                 prob: float = 0.5, switch_prob: float = 0.5, num_classes: int = 10):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob
        self.num_classes = num_classes

    def _one_hot(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.zeros(x.size(0), self.num_classes, device=x.device)
        return y.scatter_(1, x.view(-1, 1).long(), 1.0)

    def _rand_bbox(self, height: int, width: int, lam: float):
        ratio = np.sqrt(1.0 - lam)
        cut_h, cut_w = int(height * ratio), int(width * ratio)
        cy, cx = np.random.randint(height), np.random.randint(width)
        y1, y2 = np.clip(cy - cut_h // 2, 0, height), np.clip(cy + cut_h // 2, 0, height)
        x1, x2 = np.clip(cx - cut_w // 2, 0, width), np.clip(cx + cut_w // 2, 0, width)
        return y1, y2, x1, x2

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        """Devuelve (x_aug, y_a, y_b, lam) con y_a/y_b en one-hot."""
        if np.random.rand() > self.prob:
            oh = self._one_hot(y)
            return x, oh, oh, 1.0

        idx = torch.randperm(x.size(0), device=x.device)
        if np.random.rand() < self.switch_prob:  # CutMix
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            y1, y2, x1, x2 = self._rand_bbox(x.size(2), x.size(3), lam)
            x = x.clone()
            x[:, :, y1:y2, x1:x2] = x[idx][:, :, y1:y2, x1:x2]
            lam = 1.0 - ((y2 - y1) * (x2 - x1) / (x.size(-1) * x.size(-2)))
        else:  # Mixup
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            x = lam * x + (1 - lam) * x[idx]

        return x, self._one_hot(y), self._one_hot(y[idx]), lam


class SoftTargetCrossEntropy(nn.Module):
    """Cross entropy con objetivos suaves (mezcla de etiquetas one-hot)."""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        return -(target * log_probs).sum(dim=-1).mean()


def count_parameters_wo_bn(model: nn.Module) -> int:
    """Parametros que NO reciben decaimiento de peso (biases, norms, gamma)."""
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".gamma"):
            total += p.numel()
    return total
