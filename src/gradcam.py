"""
Grad-CAM para ConvNeXt.

Nota importante: en CIFAR-10 (32x32) la ultima etapa de ConvNeXt tiene resolucion
1x1, por lo que un Grad-CAM calculado ahi no aporta informacion espacial (el mapa
es una constante). Por eso se usa la **segunda etapa** (4x4), que es la ultima con
resolucion util, y el mapa se interpola a 32x32.

Uso:
    from gradcam import GradCAM
    cam = GradCAM(model, stage=-3)      # -3 = etapa 2 (4x4)
    mapa, clase = cam(x)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

__all__ = ["GradCAM", "jet_colormap", "overlay_cam"]


class GradCAM:
    """Mapa de saliencia de la clase predicha.

    stage: indice de la etapa de la que se toma la activacion
           (-3 = etapa 2 con 4x4, recomendado para CIFAR-10).
    """

    def __init__(self, model: torch.nn.Module, stage: int = -3):
        self.model = model
        self.activations = None
        self.gradients = None
        block = model.stages[stage][-1]
        self.stage = stage
        self._handles = [
            block.dwconv.register_forward_hook(self._save_activation),
            block.dwconv.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inp, out):
        self.activations = out

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """Devuelve (mapa HxW en 0..1, indice de la clase)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1).item())
        logits[0, class_idx].backward()

        acts = self.activations[0].detach()        # (C, H, W)
        grads = self.gradients[0].detach()          # (C, H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(0)                # (H, W)
        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu().numpy(), class_idx


def jet_colormap(x: np.ndarray) -> np.ndarray:
    """Mapa 'jet' aproximado (x en 0..1) -> RGB en 0..1."""
    x = np.clip(x, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def resize_cam(cam: np.ndarray, size: int = 256) -> np.ndarray:
    """Interpola un mapa pequeno (p.ej. 4x4) al tamano de visualizacion."""
    img = Image.fromarray(cam.astype(np.float32), mode="F")
    img = img.resize((size, size), Image.BILINEAR)
    out = np.asarray(img, dtype=np.float32)
    if out.max() > 0:
        out = out / out.max()
    return out


def overlay_cam(img: Image.Image, cam: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Superpone el mapa de saliencia (jet) sobre la imagen."""
    size = img.size[0]
    heat = jet_colormap(resize_cam(cam, size))
    base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    out = np.clip((1 - alpha) * base + alpha * heat, 0, 1)
    return Image.fromarray((out * 255).astype(np.uint8))
