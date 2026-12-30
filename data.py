"""MNIST at 14x14

Run `python data.py` to download the data, print a summary and save a preview.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision.utils import save_image

DATA_DIR = "data"


def load_mnist(train=True, root=DATA_DIR, device="cpu"):
    """Return (images, labels): floats in [-1, 1] of shape (N, 1, 14, 14), and ints of shape (N,).

    Downloads MNIST to `root` the first time; later calls read it from disk.
    """
    dataset = MNIST(root, train=train, download=True)
    images = dataset.data.unsqueeze(1).float() / 255  # (N, 1, 28, 28) in [0, 1]
    images = F.avg_pool2d(images, kernel_size=2)  # (N, 1, 14, 14)
    images = images * 2 - 1  # match the generator's tanh range
    return images.to(device), dataset.targets.to(device)


if __name__ == "__main__":
    for name, train in [("train", True), ("test", False)]:
        images, labels = load_mnist(train=train)
        print(
            f"{name}: images {tuple(images.shape)} {images.dtype}, "
            f"range [{images.min():.2f}, {images.max():.2f}], mean {images.mean():.3f}, "
            f"{images.numel() * images.element_size() / 1e6:.0f} MB"
        )
        print(f"  digit counts: {torch.bincount(labels, minlength=10).tolist()}")
        if train:
            preview = F.interpolate(images[:32], scale_factor=4, mode="nearest")
            Path("outputs").mkdir(exist_ok=True)
            save_image(preview, "outputs/data_preview.png", nrow=8, normalize=True, value_range=(-1, 1))
            print("  saved outputs/data_preview.png, labels:")
            for row in labels[:32].view(4, 8).tolist():
                print("   ", row)
