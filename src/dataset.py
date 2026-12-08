"""CIFAR-10 dataset loading, preprocessing, splitting, and inspection utilities."""

from collections.abc import Callable
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError, URLError

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)

DEFAULT_VAL_SIZE = 5_000
DEFAULT_BATCH_SIZE = 64
DEFAULT_SEED = 42
DEFAULT_NUM_WORKERS = 0


def load_cifar10_split(
    data_dir: Path,
    *,
    train: bool,
    transform: Callable[[Any], Any] | None = None,
    download: bool = True,
) -> datasets.CIFAR10:
    """Load a single CIFAR-10 split with optional transforms.

    Torchvision verifies local archive/extracted file integrity before
    downloading when ``download=True``, so already-present data is reused.
    """
    split_name = "train" if train else "test"
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        return datasets.CIFAR10(
            root=str(data_dir),
            train=train,
            transform=transform,
            download=download,
        )
    except (URLError, HTTPError, TimeoutError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"Failed to load CIFAR-10 {split_name} split in '{data_dir}'. "
            "Check your internet connection, proxy/firewall settings, or "
            "remove any partially downloaded files in that directory and retry. "
            f"Original error: {exc}"
        ) from exc


def load_cifar10_datasets(
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> tuple[datasets.CIFAR10, datasets.CIFAR10]:
    """Load CIFAR-10 train (50,000) and test (10,000) splits separately."""
    resolved_dir = Path(data_dir)
    train_dataset = load_cifar10_split(resolved_dir, train=True, download=True)
    test_dataset = load_cifar10_split(resolved_dir, train=False, download=True)
    return train_dataset, test_dataset


def inspect_dataset(
    train_dataset: datasets.CIFAR10,
    test_dataset: datasets.CIFAR10,
    num_samples: int = 5,
) -> None:
    """Print dataset sizes, first sample labels/classes, and one image's specs."""
    print(f"CIFAR-10 classes ({len(CIFAR10_CLASSES)}): {CIFAR10_CLASSES}")
    print(f"Training dataset size: {len(train_dataset):,} images")
    print(f"Test dataset size: {len(test_dataset):,} images")

    if tuple(train_dataset.classes) != CIFAR10_CLASSES:
        print(
            "Warning: Dataset classes differ from expected CIFAR10_CLASSES: "
            f"{train_dataset.classes}"
        )

    sample_count = min(num_samples, len(train_dataset))
    print(f"\nFirst {sample_count} training samples:")
    for idx in range(sample_count):
        _, label = train_dataset[idx]
        class_name = CIFAR10_CLASSES[label]
        print(f"  Sample {idx}: label={label} ({class_name})")

    sample_image, sample_label = train_dataset[0]
    width, height = sample_image.size
    print("\nFirst training image inspection:")
    print(f"  Class: {sample_label} ({CIFAR10_CLASSES[sample_label]})")
    print(f"  Data type: {type(sample_image).__module__}.{type(sample_image).__name__}")
    print(f"  Dimensions (W x H): {width} x {height}")
    print(f"  Color mode: {sample_image.mode}")


class TransformedDataset(Dataset[tuple[torch.Tensor, int]]):
    """Apply an explicit transform pipeline to an existing Dataset or Subset.

    Using a thin wrapper lets train and validation subsets share the underlying
    raw CIFAR-10 training data while keeping their transform pipelines isolated.
    """

    def __init__(
        self,
        dataset: Dataset[tuple[Any, int]],
        transform: Callable[[Any], torch.Tensor],
    ) -> None:
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self.dataset[index]
        return self.transform(image), label


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Build separate training (augmented) and eval (deterministic) transforms."""
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )
    return train_transform, eval_transform


def create_train_val_test_datasets(
    raw_train_dataset: datasets.CIFAR10,
    raw_test_dataset: datasets.CIFAR10,
    *,
    val_size: int = DEFAULT_VAL_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[TransformedDataset, TransformedDataset, TransformedDataset]:
    """Deterministically split raw training data (45k/5k) and apply transforms.

    The official 10,000-image test dataset remains completely separate.
    """
    total_train = len(raw_train_dataset)
    if not 0 < val_size < total_train:
        raise ValueError(
            f"val_size must be between 1 and {total_train - 1}, got {val_size}."
        )

    train_size = total_train - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        raw_train_dataset,
        [train_size, val_size],
        generator=generator,
    )

    train_transform, eval_transform = get_transforms()
    train_ds = TransformedDataset(train_subset, train_transform)
    val_ds = TransformedDataset(val_subset, eval_transform)
    test_ds = TransformedDataset(raw_test_dataset, eval_transform)
    return train_ds, val_ds, test_ds


def build_dataloaders(
    train_ds: Dataset[tuple[torch.Tensor, int]],
    val_ds: Dataset[tuple[torch.Tensor, int]],
    test_ds: Dataset[tuple[torch.Tensor, int]],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Wrap train, validation, and test datasets into DataLoaders."""
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader


def create_dataloaders(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    val_size: int = DEFAULT_VAL_SIZE,
    seed: int = DEFAULT_SEED,
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders for CIFAR-10."""
    raw_train_dataset, raw_test_dataset = load_cifar10_datasets(data_dir)
    train_ds, val_ds, test_ds = create_train_val_test_datasets(
        raw_train_dataset,
        raw_test_dataset,
        val_size=val_size,
        seed=seed,
    )
    return build_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size=batch_size,
        num_workers=num_workers,
    )


def inspect_batch(dataloader: DataLoader, split_name: str = "train") -> None:
    """Fetch one batch from a DataLoader and print tensor shape/type/value stats."""
    images, labels = next(iter(dataloader))
    print(f"\nBatch inspection ({split_name}):")
    print(f"  Batch size: {images.shape[0]}")
    print(f"  Image tensor shape: {tuple(images.shape)}")
    print(f"  Label tensor shape: {tuple(labels.shape)}")
    print(f"  Image tensor dtype: {images.dtype}")
    print(f"  Min normalized value: {images.min().item():.4f}")
    print(f"  Max normalized value: {images.max().item():.4f}")


def main() -> int:
    """Entry point for running CIFAR-10 dataset loading, splitting, and inspection."""
    print(f"Using data directory: {DEFAULT_DATA_DIR}")
    try:
        raw_train_dataset, raw_test_dataset = load_cifar10_datasets(DEFAULT_DATA_DIR)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    inspect_dataset(raw_train_dataset, raw_test_dataset)

    train_ds, val_ds, test_ds = create_train_val_test_datasets(
        raw_train_dataset,
        raw_test_dataset,
        val_size=DEFAULT_VAL_SIZE,
        seed=DEFAULT_SEED,
    )
    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size=DEFAULT_BATCH_SIZE,
        num_workers=DEFAULT_NUM_WORKERS,
    )

    print("\nSplit and DataLoader summary:")
    print(f"  Train subset size: {len(train_ds):,} (batches: {len(train_loader)})")
    print(f"  Validation subset size: {len(val_ds):,} (batches: {len(val_loader)})")
    print(f"  Test dataset size: {len(test_ds):,} (batches: {len(test_loader)})")
    print(
        "  Separate train/val transforms: "
        f"{train_ds.transform is not val_ds.transform}"
    )

    inspect_batch(train_loader, split_name="train")
    inspect_batch(val_loader, split_name="validation")
    inspect_batch(test_loader, split_name="test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
