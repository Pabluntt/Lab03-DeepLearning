import torch
from torch import nn


class FaceCNN1D(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        num_classes: int,
        channels: tuple[int, int] = (16, 32),
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if latent_dim < 1 or num_classes < 2:
            raise ValueError("latent_dim debe ser positivo y num_classes al menos 2.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size debe ser impar y positivo.")
        padding = kernel_size // 2
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.channels = channels
        self.kernel_size = kernel_size
        self.dropout_rate = dropout
        self.architecture_name = "cnn1d"
        self.features = nn.Sequential(
            nn.Conv1d(1, channels[0], kernel_size, padding=padding),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels[0], channels[1], kernel_size, padding=padding),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(channels[1] * latent_dim, num_classes)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim != 3 or codes.shape[1:] != (1, self.latent_dim):
            raise ValueError(f"Se esperaba [B, 1, {self.latent_dim}], recibido {tuple(codes.shape)}.")
        return self.classifier(torch.flatten(self.features(codes), start_dim=1))


def build_face_classifier(
    architecture: str,
    latent_dim: int,
    num_classes: int,
    width: int = 16,
    channels: tuple[int, int] | None = None,
    kernel_size: int = 3,
    dropout: float = 0.2,
):
    if architecture == "cnn1d":
        channels = channels or (width, 2 * width)
        return FaceCNN1D(latent_dim, num_classes, channels, kernel_size, dropout)
    if architecture == "fcn1d":
        try:
            from tsai.models.FCN import FCN
        except ImportError as error:
            raise ImportError("FCN-1D requiere tsai. Instálalo con: pip install tsai") from error
        model = FCN(c_in=1, c_out=num_classes, layers=[width, 2 * width, width], kss=[7, 5, 3])
        model.latent_dim = latent_dim
        model.num_classes = num_classes
        model.architecture_name = "fcn1d"
        model.model_config = {"width": width, "layers": [width, 2 * width, width], "kernels": [7, 5, 3]}
        return model
    raise ValueError(f"Clasificador desconocido: {architecture}")
