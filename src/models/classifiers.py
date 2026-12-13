from __future__ import annotations

import os
import sys

import torch
from torch import nn


class LatentCNN1D(nn.Module):
    """CNN 1D propia sobre el vector latente z: entrada [B, 1, d].
    Arquitectura alineada al codigo base/PDF: Conv1d(w)->Conv1d(2w)->Flatten->Dropout->Linear.
    """

    def __init__(self, latent_dim: int, n_classes: int, channels: int = 32, kernel: int = 3, dropout: float = 0.3):
        super().__init__()
        padding = kernel // 2
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=kernel, padding=padding),
            nn.ReLU(),
            nn.Conv1d(channels, 2 * channels, kernel_size=kernel, padding=padding),
            nn.ReLU(),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(2 * channels * latent_dim, n_classes),
        )

    def forward(self, z):
        # z: [B,1,d] o [B,d]
        if z.ndim == 3:
            z = z.squeeze(1)
        return self.net(z.unsqueeze(1))


def build_classifier(arch: str, latent_dim: int, n_classes: int, channels: int = 32, dropout: float = 0.3, kernel: int = 3) -> nn.Module:
    arch = arch.lower().strip()
    if arch == "cnn1d":
        return LatentCNN1D(latent_dim=latent_dim, n_classes=n_classes, channels=channels, kernel=kernel, dropout=dropout)
    if arch == "fcn":
        # FCN de tsai: arquitectura fija segun PDF [w,2w,w], kernels [7,5,3]
        # fastdownload (importado por tsai) usa fcntl, que no existe en Windows.
        # Este fallback solo cubre el bloqueo de archivos no necesario en el
        # uso local del laboratorio; otros sistemas usan el módulo estándar.
        if os.name == "nt":
            try:
                import fcntl  # noqa: F401
            except ModuleNotFoundError:
                from ..compat import fcntl as windows_fcntl

                sys.modules["fcntl"] = windows_fcntl
        try:
            from tsai.models.FCN import FCN
        except Exception:
            from tsai.all import FCN  # type: ignore
        w = int(channels)
        return FCN(c_in=1, c_out=n_classes, layers=[w, 2 * w, w], kss=[7, 5, 3])
    raise ValueError(f"Arquitectura no soportada: {arch}")
