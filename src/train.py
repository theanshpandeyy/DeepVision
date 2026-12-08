"""Training pipeline for CIFAR-10 CNN classification with early stopping."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    CIFAR10_CLASSES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    DEFAULT_VAL_SIZE,
    PROJECT_ROOT,
    create_dataloaders,
)
from src.model import CIFAR10CNN, count_trainable_parameters

DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_cifar10_cnn.pth"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "outputs" / "reports" / "training_history.json"


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and output paths for CNN training."""

    epochs: int = 20
    min_epochs: int = 10
    patience: int = 5
    learning_rate: float = 0.001
    batch_size: int = DEFAULT_BATCH_SIZE
    val_size: int = DEFAULT_VAL_SIZE
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    min_delta: float = 0.0
    data_dir: Path = DEFAULT_DATA_DIR
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH
    history_path: Path = DEFAULT_HISTORY_PATH

    def to_serializable_dict(self) -> dict[str, object]:
        """Convert config fields into JSON/checkpoint-friendly primitives."""
        raw = asdict(self)
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in raw.items()
        }


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible weight initialization and shuffling."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total_samples = 0

    progress = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Train]",
        leave=False,
    )
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{running_loss / total_samples:.4f}",
            acc=f"{correct / total_samples:.4f}",
        )

    return running_loss / total_samples, correct / total_samples


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    """Run one validation epoch without gradients and return (average_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total_samples = 0

    progress = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Val]  ",
        leave=False,
    )
    with torch.no_grad():
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

            progress.set_postfix(
                loss=f"{running_loss / total_samples:.4f}",
                acc=f"{correct / total_samples:.4f}",
            )

    return running_loss / total_samples, correct / total_samples


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float,
    config: TrainConfig,
) -> None:
    """Save the best-performing model checkpoint to disk."""
    config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "num_classes": len(CIFAR10_CLASSES),
            "class_names": CIFAR10_CLASSES,
            "config": config.to_serializable_dict(),
        },
        config.checkpoint_path,
    )


def save_history(history: dict[str, object], history_path: Path) -> None:
    """Persist training and validation metrics history as formatted JSON."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)


def train_model(config: TrainConfig) -> dict[str, object]:
    """Train CIFAR10CNN with Adam, CrossEntropyLoss, and val-loss early stopping."""
    if config.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {config.epochs}.")
    if config.min_epochs < 1:
        raise ValueError(f"min_epochs must be >= 1, got {config.min_epochs}.")
    if config.patience < 1:
        raise ValueError(f"patience must be >= 1, got {config.patience}.")

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Discard test_loader so test data is never touched during training or tuning.
    train_loader, val_loader, _ = create_dataloaders(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        val_size=config.val_size,
        seed=config.seed,
        num_workers=config.num_workers,
    )

    model = CIFAR10CNN(num_classes=len(CIFAR10_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config.learning_rate)

    print(f"Device: {device}")
    print(f"Model: {model.__class__.__name__} ({count_trainable_parameters(model):,} trainable params)")
    print(
        f"Train samples: {len(train_loader.dataset):,} | "
        f"Val samples: {len(val_loader.dataset):,} | "
        f"Batch size: {config.batch_size}"
    )
    print(
        f"Optimizer: Adam(lr={config.learning_rate}) | "
        f"Max epochs: {config.epochs} | Min epochs: {config.min_epochs} | "
        f"Early stopping patience: {config.patience}\n"
    )

    history: dict[str, object] = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "best_val_acc": 0.0,
        "stopped_early": False,
        "epochs_completed": 0,
        "device": str(device),
        "config": config.to_serializable_dict(),
    }

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    epoch_bar = tqdm(range(1, config.epochs + 1), desc="Training Progress", unit="epoch")
    for epoch in epoch_bar:
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, config.epochs
        )
        val_loss, val_acc = validate_one_epoch(
            model, val_loader, criterion, device, epoch, config.epochs
        )

        history["epochs"].append(epoch)  # type: ignore[union-attr]
        history["train_loss"].append(train_loss)  # type: ignore[union-attr]
        history["val_loss"].append(val_loss)  # type: ignore[union-attr]
        history["train_acc"].append(train_acc)  # type: ignore[union-attr]
        history["val_acc"].append(val_acc)  # type: ignore[union-attr]
        history["epochs_completed"] = epoch

        improved = val_loss < (best_val_loss - config.min_delta)
        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            history["best_epoch"] = epoch
            history["best_val_loss"] = val_loss
            history["best_val_acc"] = val_acc
            save_checkpoint(
                model,
                optimizer,
                epoch,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                config,
            )
            status_tag = "* saved best checkpoint"
        else:
            epochs_without_improvement += 1
            if epoch < config.min_epochs and epochs_without_improvement >= config.patience:
                status_tag = (
                    f"no val_loss improvement ({epochs_without_improvement}/{config.patience}; "
                    f"early stopping deferred until epoch {config.min_epochs})"
                )
            else:
                status_tag = (
                    f"no val_loss improvement ({epochs_without_improvement}/{config.patience})"
                )

        epoch_bar.set_postfix(
            tr_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_acc=f"{val_acc:.4f}",
        )
        tqdm.write(
            f"Epoch {epoch:02d}/{config.epochs:02d} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f} | {status_tag}"
        )

        # Enforce minimum epoch requirement before allowing early stopping.
        if epoch >= config.min_epochs and epochs_without_improvement >= config.patience:
            history["stopped_early"] = True
            tqdm.write(
                f"\nEarly stopping triggered at epoch {epoch} "
                f"(best val_loss={best_val_loss:.4f} at epoch {history['best_epoch']})."
            )
            break

    save_history(history, config.history_path)
    print("\nTraining finished.")
    print(
        f"Best epoch: {history['best_epoch']} | "
        f"Best val_loss: {history['best_val_loss']:.4f} | "
        f"Best val_acc: {history['best_val_acc']:.4f}"
    )
    print(f"Best model checkpoint: {config.checkpoint_path}")
    print(f"Training history saved: {config.history_path}")
    return history


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    """Parse optional CLI overrides into a TrainConfig instance."""
    parser = argparse.ArgumentParser(description="Train CIFAR10CNN on CIFAR-10.")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum training epochs.")
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=10,
        help="Minimum epochs to complete before early stopping can trigger.",
    )
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience.")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Mini-batch size for train/validation DataLoaders.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    args = parser.parse_args(argv)
    return TrainConfig(
        epochs=args.epochs,
        min_epochs=args.min_epochs,
        patience=args.patience,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
    )


def main() -> int:
    """CLI entry point for CIFAR-10 CNN training."""
    config = parse_args()
    try:
        train_model(config)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
