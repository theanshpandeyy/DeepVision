"""Convolutional Neural Network (CNN) architecture for CIFAR-10 classification."""

import torch
from torch import nn


class CIFAR10CNN(nn.Module):
    """Custom 3-block CNN for classifying 32x32 RGB CIFAR-10 images.

    Spatial progression for input (N, 3, 32, 32):
      - Block 1 (3 -> 32):   (N, 32, 16, 16)
      - Block 2 (32 -> 64):  (N, 64, 8, 8)
      - Block 3 (64 -> 128): (N, 128, 4, 4)
      - Classifier head:     (N, 2048) -> (N, 256) -> (N, num_classes)
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.25) -> None:
        super().__init__()
        channel_stages = ((3, 32), (32, 64), (64, 128))
        self.features = nn.Sequential(
            *(self._make_conv_block(in_ch, out_ch) for in_ch, out_ch in channel_stages)
        )
        # 3 MaxPool2d(2, 2) layers downsample 32x32 inputs to 4x4 feature maps.
        flattened_dim = 128 * 4 * 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(flattened_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    @staticmethod
    def _make_conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        """Build one Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d block."""
        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,  # BatchNorm2d provides the learnable channel bias.
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits of shape (N, num_classes) without Softmax."""
        x = self.features(x)
        return self.classifier(x)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def verify_model() -> None:
    """Run a dummy forward pass to validate output shape and parameter count."""
    model = CIFAR10CNN(num_classes=10)
    model.eval()

    dummy_input = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        output = model(dummy_input)

    trainable_params = count_trainable_parameters(model)
    print(f"Model: {model.__class__.__name__}")
    print(f"Input shape: {tuple(dummy_input.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Total trainable parameters: {trainable_params:,}")

    assert output.shape == (1, 10), (
        f"Expected output shape (1, 10), got {tuple(output.shape)}"
    )
    print("Verification passed: output shape confirmed as (1, 10) raw logits.")


def main() -> int:
    """Entry point for running model architecture verification."""
    verify_model()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
