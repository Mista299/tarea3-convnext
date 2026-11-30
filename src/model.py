"""
ConvNeXt: "A ConvNet for the 2020s" (Liu et al., CVPR 2022).

Implementacion desde cero (sin torchvision.models) de la topologia completa:
  - Stem "patchify": Conv 4x4 / stride 4 + LayerNorm
  - 4 etapas (stages) con bloques ConvNeXt:
        DWConv 7x7 (depthwise) -> LayerNorm -> Linear(4d) -> GELU -> Linear(d)
        -> Conv 1x1 -> LayerScale (gamma) -> suma residual (+ DropPath)
  - Downsample entre etapas: LayerNorm -> Conv 2x2 / stride 2
  - Cabecera (head): LayerNorm -> Global Average Pool -> Linear

Referencia: Z. Liu et al., "A ConvNet for the 2020s", CVPR 2022, arXiv:2201.03545.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ConvNeXt",
    "ConvNeXtBlock",
    "CNNBaseline",
    "build_model",
    "MODEL_CONFIGS",
    "count_parameters",
    "estimate_macs",
]


# --------------------------------------------------------------------------- #
#  Utilidades de la arquitectura
# --------------------------------------------------------------------------- #
class DropPath(nn.Module):
    """Stochastic depth: descarta (a escala) la rama residual durante el entrenamiento.

    Se aplica sobre la rama principal del bloque (no sobre la adicion residual),
    de modo que la expectativa de la activacion se conserva durante el test.
    """

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        if self.scale_by_keep:
            mask = mask.div(keep_prob)
        return x * mask

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob:.3f}"


class LayerNorm(nn.Module):
    """LayerNorm sobre la dimension de canales (equivalente a channels_last en PyTorch).

    Normaliza cada posicion espacial usando la media y la varianza de los canales,
    que es exactamente lo que hace el LayerNorm de la implementacion oficial
    (que trabaja con tensores NDHWC).
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    """Bloque ConvNeXt (Liu et al., 2022).

    Secuencia interna:
        1. Depthwise Conv 7x7            (k=7, groups=dim)  -> mezcla espacial
        2. LayerNorm                      (normaliza por canal)
        3. MLP: d -> 4d, GELU, 4d -> d    (ratio 4, salvo etapas 1-2)
        4. LayerScale: x * gamma          (gamma init 1e-6, entrenable)
        5. Suma residual:  x_out = x_in + gamma * f(x_in)
        6. Stochastic depth (DropPath) sobre la rama principal

    Nota sobre el MLP
    -----------------
    El paper implementa el MLP con capas ``Linear`` sobre un tensor NDHWC
    (channels-last). Aqui se ofrece la misma maths con convoluciones 1x1 sobre
    NCHW (una conv 1x1 es exactamente una transformacion lineal por posicion) que
    resulta mas eficiente en CPU. Con ``mlp_impl="linear"`` se reproduce
    literalmente la version del paper (permute NDHWC + nn.Linear).
    """

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-6,
        mlp_impl: str = "conv",
    ):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.mlp_impl = mlp_impl

        # (1) Convolucion depthwise 7x7: cada canal se mezcla con sus vecinos.
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        # (2) Normalizacion
        self.norm = LayerNorm(dim)
        # (3) MLP: expansion -> GELU -> proyeccion
        if mlp_impl == "linear":
            self.pwconv1 = nn.Linear(dim, hidden_dim)
            self.act = nn.GELU()
            self.pwconv2 = nn.Linear(hidden_dim, dim)
        else:  # equivalente con Conv 1x1 (equivalente matematico, mas rapido en CPU)
            self.pwconv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
            self.act = nn.GELU()
            self.pwconv2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        # (4) LayerScale
        self.gamma = (
            nn.Parameter(torch.ones(dim) * layer_scale_init)
            if layer_scale_init > 0
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = self.dwconv(x)          # (1) depthwise 7x7
        x = self.norm(x)            # (2) LayerNorm sobre los canales
        if self.mlp_impl == "linear":
            # Version literal del paper: MLP con nn.Linear sobre tensor NDHWC
            x = x.permute(0, 2, 3, 1)   # N -> NDHWC
            x = self.pwconv1(x)         # (3) MLP expandido
            x = self.act(x)             #     GELU
            x = self.pwconv2(x)         #     MLP proyectado
            if self.gamma is not None:
                x = self.gamma * x      # (4) LayerScale
            x = x.permute(0, 3, 1, 2)   # de vuelta a NCHW
        else:
            x = self.pwconv1(x)         # (3) MLP expandido (Conv 1x1)
            x = self.act(x)             #     GELU
            x = self.pwconv2(x)         #     MLP proyectado (Conv 1x1)
            if self.gamma is not None:  # (4) LayerScale
                x = self.gamma[:, None, None] * x
        x = self.drop_path(x)       # (5) stochastic depth
        return shortcut + x         # (6) conexion residual


class ConvNeXt(nn.Module):
    """Red completa ConvNeXt.

    Parametros
    ----------
    depths      : numero de bloques por etapa (stages 1..4)
    dims        : numero de canales por etapa
    mlp_ratios  : ratio de expansion del MLP por etapa (4 en ConvNeXt-Tiny/Base)
    """

    def __init__(
        self,
        in_chans: int = 3,
        num_classes: int = 10,
        depths: Sequence[int] = (3, 3, 9, 3),
        dims: Sequence[int] = (96, 192, 384, 768),
        mlp_ratios: Sequence[float] = (4.0, 4.0, 4.0, 4.0),
        drop_path_rate: float = 0.0,
        layer_scale_init: float = 1e-6,
        patch_size: int = 4,
        image_size: int = 224,
        mlp_impl: str = "conv",
    ):
        super().__init__()
        self.depths = list(depths)
        self.dims = list(dims)

        # ------------------------------------------------------------------ #
        # 0) STEM: "patchify" + normalizacion
        # ------------------------------------------------------------------ #
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=patch_size, stride=patch_size),
            LayerNorm(dims[0]),
        )
        self.downsample_layers.append(stem)

        # ------------------------------------------------------------------ #
        # 1..4) ETAPAS: downsample + bloques ConvNeXt
        # ------------------------------------------------------------------ #
        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            # Downsample (salvo la primera etapa): LN -> Conv 2x2 stride 2
            if i > 0:
                self.downsample_layers.append(
                    nn.Sequential(
                        LayerNorm(dims[i - 1]),
                        nn.Conv2d(dims[i - 1], dims[i], kernel_size=2, stride=2),
                    )
                )
            blocks = []
            for _ in range(depths[i]):
                blocks.append(
                    ConvNeXtBlock(
                        dim=dims[i],
                        mlp_ratio=mlp_ratios[i],
                        drop_path=dp_rates[cur],
                        layer_scale_init=layer_scale_init,
                        mlp_impl=mlp_impl,
                    )
                )
                cur += 1
            self.stages.append(nn.Sequential(*blocks))

        # ------------------------------------------------------------------ #
        # 5) CABECERA: LN -> GAP -> Linear
        # ------------------------------------------------------------------ #
        self.norm = LayerNorm(dims[-1])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)

    # -- inicializacion ---------------------------------------------------- #
    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # -- forward ------------------------------------------------------------ #
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.norm(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


class CNNBaseline(nn.Module):
    """CNN clasica de referencia (para comparar contra ConvNeXt).

    Misma macro-estructura (4 etapas con la misma resolucion y los mismos
    canales que ConvNeXt: 8x8 -> 4x4 -> 2x2 -> 1x1) pero con bloques canonicos:
    Conv 3x3 - BN - ReLU - Conv 3x3 - BN - ReLU, mas MaxPool al final de cada etapa.
    Sirve para aislar el efecto del diseno de ConvNeXt (MLP, LayerScale, GELU, DWConv).
    """

    def __init__(self, in_chans: int = 3, num_classes: int = 10,
                 depths: Sequence[int] = (3, 3, 9, 3),
                 dims: Sequence[int] = (64, 128, 256, 512)):
        super().__init__()
        # Stem equivalente al "patchify" de ConvNeXt (4x4 stride 4 -> 8x8)
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.ModuleList()
        for i, dim_out in enumerate(dims):
            blocks = [self._block(dims[max(i - 1, 0)], dim_out)]
            blocks += [self._block(dim_out, dim_out) for _ in range(depths[i] - 1)]
            if i < len(dims) - 1:          # la ultima etapa no reduce resolucion
                blocks.append(nn.MaxPool2d(2))
            self.stages.append(nn.Sequential(*blocks))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(dims[-1], num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for s in self.stages:
            x = s(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class CNNBlockNet(nn.Module):
    """Variante de control: misma macro-arquitectura de ConvNeXt pero con bloques CNN clasicos.

    Sirve para aislar experimentalmente el efecto del diseno del bloque ConvNeXt
    (DWConv 7x7 + LayerNorm + MLP/GELU + LayerScale) frente a un bloque canonico
    Conv3x3 - BN - ReLU x2 con conexion residual.

    - stem:     Conv 4x4 stride 4 ("patchify") + BN + ReLU
    - etapas:   Conv3x3-BN-ReLU x2 + shortcut, downsample = AvgPool2d(2)
    - cabeza:   GAP + Linear
    """

    def __init__(self, in_chans: int = 3, num_classes: int = 10,
                 depths: Sequence[int] = (3, 3, 9, 3),
                 dims: Sequence[int] = (64, 128, 256, 512)):
        super().__init__()
        self.dims = list(dims)
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU(inplace=True),
        )
        self.downsample_layers = nn.ModuleList()
        self.stages = nn.ModuleList()
        for i, dim_out in enumerate(dims):
            if i > 0:
                self.downsample_layers.append(nn.AvgPool2d(2))
            blocks = [self._block(dims[max(i - 1, 0)], dim_out)]
            blocks += [self._block(dim_out, dim_out) for _ in range(depths[i] - 1)]
            self.stages.append(nn.Sequential(*blocks))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(dims[-1], num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            if i > 0:
                x = self.downsample_layers[i - 1](x)
            x = stage(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# --------------------------------------------------------------------------- #
#  Configuraciones y construccion
# --------------------------------------------------------------------------- #
#: Configuraciones oficiales (imagenes de 224x224) y adaptaciones para CIFAR-10.
MODEL_CONFIGS = {
    # --- ConvNeXt oficiales (Liu et al., 2022) ---
    "convnext_tiny": dict(depths=(3, 3, 9, 3), dims=(96, 192, 384, 768),
                          mlp_ratios=(4, 4, 4, 4), patch_size=4, image_size=224),
    "convnext_small": dict(depths=(3, 3, 27, 3), dims=(96, 192, 384, 768),
                           mlp_ratios=(4, 4, 4, 4), patch_size=4, image_size=224),
    "convnext_base": dict(depths=(3, 3, 27, 3), dims=(128, 256, 512, 1024),
                           mlp_ratios=(4, 4, 4, 4), patch_size=4, image_size=224),
    "convnext_large": dict(depths=(3, 3, 27, 3), dims=(192, 384, 768, 1536),
                           mlp_ratios=(4, 4, 4, 4), patch_size=4, image_size=224),
    # --- Adaptacion a 32x32 (CIFAR-10): el patchify 4x4 deja mapas de 8x8 ---
    "convnext_cifar": dict(depths=(3, 3, 9, 3), dims=(64, 128, 256, 512),
                           mlp_ratios=(2, 2, 4, 4), patch_size=4, image_size=32),
    "convnext_cifar_small": dict(depths=(3, 3, 9, 3), dims=(48, 96, 192, 384),
                                 mlp_ratios=(2, 2, 4, 4), patch_size=4, image_size=32),
    # --- Controles para la comparacion experimental ---
    "cnn_block_cifar": dict(depths=(3, 3, 9, 3), dims=(64, 128, 256, 512), image_size=32),
    # --- CNN clasica de referencia ---
    "cnn_baseline": dict(depths=(3, 3, 9, 3), dims=(64, 128, 256, 512), image_size=32),
}


def build_model(name: str, num_classes: int = 10, drop_path_rate: float = 0.0,
                layer_scale_init: float = 1e-6, mlp_impl: str = "conv") -> nn.Module:
    """Construye el modelo pedido por nombre.

    mlp_impl
    --------
    "conv"  : MLP con convoluciones 1x1 (equivalente matematico, mas rapido en CPU).
    "linear": MLP con nn.Linear + permute a channels-last (literalmente el paper).
    """
    if name not in MODEL_CONFIGS:
        raise ValueError(f"Modelo desconocido: {name}. Opciones: {list(MODEL_CONFIGS)}")
    cfg = dict(MODEL_CONFIGS[name])

    if name == "cnn_baseline":
        return CNNBaseline(num_classes=num_classes, depths=cfg["depths"], dims=cfg["dims"])
    if name == "cnn_block_cifar":
        return CNNBlockNet(num_classes=num_classes, depths=cfg["depths"], dims=cfg["dims"])

    return ConvNeXt(
        in_chans=3,
        num_classes=num_classes,
        depths=cfg["depths"],
        dims=cfg["dims"],
        mlp_ratios=cfg["mlp_ratios"],
        drop_path_rate=drop_path_rate,
        layer_scale_init=layer_scale_init,
        patch_size=cfg["patch_size"],
        image_size=cfg["image_size"],
        mlp_impl=mlp_impl,
    )


# --------------------------------------------------------------------------- #
#  Metricas de costo computacional
# --------------------------------------------------------------------------- #
def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    params = model.parameters()
    if trainable_only:
        params = (p for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in params)


def estimate_macs(model: nn.Module, input_size: int = 32) -> int:
    """Cuenta MACs (multiplicaciones-acumulaciones) de una pasada hacia adelante.

    Se usan hooks sobre Conv2d y Linear; para los ConvTranspose/ pooling no se
    cuentan (la convencion del paper reporta GFLOPs = MACs / 1e9).
    """
    macs = 0
    handles = []

    def conv_hook(m, inp, out):
        nonlocal macs
        out_elems = out.shape[2] * out.shape[3] * out.shape[1]
        kernel_ops = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        macs += out_elems * kernel_ops

    def linear_hook(m, inp, out):
        nonlocal macs
        macs += out.numel() * m.in_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, input_size, input_size))
    for h in handles:
        h.remove()
    return macs


def model_summary(model: nn.Module, input_size: int = 32) -> dict:
    """Resumen compacto de un modelo: parametros, MACs y FLOPs.

    Convencion: el paper reporta "GFLOPs" usando 1 MAC = 1 FLOP, de modo que
    ConvNeXt-Tiny aparece como 4,5 GFLOPs (nosotros: 4,46 G MACs).
    """
    n_params = count_parameters(model)
    macs = estimate_macs(model, input_size)
    return {
        "params_M": n_params / 1e6,
        "macs_G": macs / 1e9,
        "gflops_paper": macs / 1e9,
        "flops_2x_G": 2 * macs / 1e9,
    }
