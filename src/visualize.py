"""
Prueba funcional visual: predicciones sobre el conjunto de prueba y mapas de saliencia
Grad-CAM de la ultima etapa de ConvNeXt.

Salidas:
  figures/09_gradcam.png        rejilla de ejemplos con prediccion y mapa de calor
  figures/11_predicciones.png   rejilla de predicciones correctas e incorrectas
  results/predictions.json      predicciones crudas (indice, real, predicho, confianza)

Uso:
    python src/visualize.py --run results/convnext_cifar --model convnext_cifar
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import CIFAR10_MEAN, CIFAR10_STD, get_cifar10_loaders  # noqa: E402
from gradcam import GradCAM, overlay_cam  # noqa: E402
from model import build_model  # noqa: E402
from utils import ensure_dir, save_json  # noqa: E402

FIG = Path("figures")
C_PRIMARY = "#264653"
C_SECOND = "#2A9D8F"
C_ACCENT = "#E76F51"


# --------------------------------------------------------------------------- #
#  Utilidades de imagen
# --------------------------------------------------------------------------- #
def denormalize(x: torch.Tensor) -> np.ndarray:
    """(C,H,W) normalizado -> (H,W,C) uint8."""
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    img = (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


class GradCAM:
    """Grad-CAM sobre la salida de la ultima etapa (antes de la cabeza)."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = []
        # La etapa 2 (4x4) es la ultima con resolucion espacial util en CIFAR-10:
        # la etapa 4 es 1x1 y su mapa de saliencia seria constante.
        last_stage = model.stages[-3][-1]
        self._handles.append(last_stage.dwconv.register_forward_hook(self._save_activation))
        self._handles.append(last_stage.dwconv.register_full_backward_hook(self._save_gradient))

    def _save_activation(self, module, inp, out):
        self.activations = out

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove(self):
        for h in self._handles:
            h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1).item())
        score = logits[:, class_idx].sum()
        score.backward()

        acts = self.activations[0].detach()          # (C, H, W)
        grads = self.gradients[0].detach()            # (C, H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)  # GAP de los gradientes
        cam = (weights * acts).sum(0)                  # (H, W)
        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.numpy(), class_idx


# --------------------------------------------------------------------------- #
def load_model(model_name: str, ckpt_path: Path) -> torch.nn.Module:
    model = build_model(model_name, num_classes=10)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="Visualizacion de predicciones y Grad-CAM")
    p.add_argument("--run", default="results/convnext_cifar")
    p.add_argument("--model", default=None)
    p.add_argument("--data-root", default="data")
    p.add_argument("--n", type=int, default=8, help="numero de ejemplos en la rejilla")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out-prefix", default="09_gradcam")
    args = p.parse_args()

    run_dir = Path(args.run)
    ckpt = run_dir / "final_best.pth"
    if not ckpt.exists():
        ckpt = run_dir / "best.pth"
    model_name = args.model
    if model_name is None:
        import json
        model_name = json.loads((run_dir / "summary.json").read_text())["model"]

    model = load_model(model_name, ckpt)
    _, _, test_loader, classes = get_cifar10_loaders(
        root=args.data_root, batch_size=args.batch, test_batch_size=args.batch,
        workers=2, train_subset=64, val_size=64, download=False, aug="light",
    )

    cam_fn = GradCAM(model)
    ensure_dir(FIG)

    # --- 1) rejilla Grad-CAM sobre un batch -------------------------------- #
    x, y = next(iter(test_loader))
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    preds = probs.argmax(1)

    n = min(args.n, x.size(0))
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3.6))
    for i in range(n):
        cam, cls = cam_fn(x[i:i + 1])
        ax = axes[0, i]
        ax.imshow(denormalize(x[i]))
        ax.axis("off")
        ok = int(preds[i].item() == y[i].item())
        ax.set_title(f"{classes[int(y[i])]} -> {classes[int(preds[i])]}",
                     fontsize=8, color=C_SECOND if ok else C_ACCENT,
                     fontweight="bold" if not ok else "normal")
        ax2 = axes[1, i]
        ax2.imshow(overlay_cam(Image.fromarray(denormalize(x[i])), cam))
        ax2.axis("off")
        ax2.set_xlabel(f"{probs[i].max():.0%}", fontsize=7.5, color=C_PRIMARY)
    axes[0, 0].set_ylabel("entrada", fontsize=8.5, color=C_PRIMARY)
    fig.suptitle("Grad-CAM: que zonas de la imagen usa la red para decidir",
                 fontsize=10.5, fontweight="bold", color=C_PRIMARY, y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / f"{args.out_prefix}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [ok] {FIG / f'{args.out_prefix}.png'}")

    # --- 2) rejilla de aciertos y fallos ----------------------------------- #
    all_x, all_y, all_p = [], [], []
    for xb, yb in test_loader:
        with torch.no_grad():
            pb = torch.softmax(model(xb), dim=1)
        all_x.append(xb)
        all_y.append(yb)
        all_p.append(pb)
    X = torch.cat(all_x)
    Y = torch.cat(all_y)
    P_all = torch.cat(all_p)
    P = P_all.argmax(1)
    ok_mask = P == Y
    err_mask = ~ok_mask

    n_ok = args.n // 2
    idx_ok = torch.where(ok_mask)[0][:n_ok].tolist()
    idx_err = torch.where(err_mask)[0][:args.n - n_ok].tolist()

    fig, axes = plt.subplots(2, args.n, figsize=(1.5 * args.n, 3.6))
    for i in range(args.n):
        ax = axes[0, i]
        ax.axis("off")
        if i < len(idx_ok):
            j = idx_ok[i]
            ax.imshow(denormalize(X[j]))
            ax.set_title(f"{classes[int(Y[j])]} -> {classes[int(P[j])]}", fontsize=8,
                         color=C_SECOND)
        ax2 = axes[1, i]
        ax2.axis("off")
        if i < len(idx_err):
            j = idx_err[i]
            ax2.imshow(denormalize(X[j]))
            ax2.set_title(f"{classes[int(Y[j])]} -> {classes[int(P[j])]}", fontsize=8,
                          color=C_ACCENT)
    fig.suptitle("Predicciones sobre el conjunto de prueba "
                 "(arriba: correctas | abajo: errores)",
                 fontsize=10.5, fontweight="bold", color=C_PRIMARY, y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "11_predicciones.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [ok] {FIG / '11_predicciones.png'}")

    # --- 3) predicciones crudas (muestra) ---------------------------------- #
    sample = list(range(min(200, len(Y))))
    save_json("results/predictions.json", {
        "n_test": int(len(Y)),
        "accuracy": float(ok_mask.float().mean() * 100),
        "items": [{"idx": int(i), "true": classes[int(Y[i])], "pred": classes[int(P[i])],
                   "confidence": float(P_all[i].max())} for i in sample],
    })
    cam_fn.remove()


if __name__ == "__main__":
    main()
