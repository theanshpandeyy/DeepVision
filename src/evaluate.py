"""Evaluation pipeline for the trained CIFAR-10 CNN on the official test set."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend for headless figure export.

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    CIFAR10_CLASSES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_NUM_WORKERS,
    PROJECT_ROOT,
    TransformedDataset,
    get_transforms,
    load_cifar10_split,
)
from src.model import CIFAR10CNN

DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_cifar10_cnn.pth"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "evaluation_report.json"
DEFAULT_FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures" / "confusion_matrix.png"


@dataclass(frozen=True)
class EvalConfig:
    """Paths and runtime options for test-set evaluation."""

    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH
    data_dir: Path = DEFAULT_DATA_DIR
    report_path: Path = DEFAULT_REPORT_PATH
    figure_path: Path = DEFAULT_FIGURE_PATH
    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[CIFAR10CNN, dict[str, object], tuple[str, ...]]:
    """Load a saved checkpoint on target device and reconstruct CIFAR10CNN."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. "
            "Run 'python -m src.train' first to generate the trained model checkpoint."
        )

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load checkpoint from '{checkpoint_path}': {exc}"
        ) from exc

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError(
            f"Invalid checkpoint format in '{checkpoint_path}': missing 'model_state_dict'."
        )

    class_names = tuple(checkpoint.get("class_names", CIFAR10_CLASSES))
    num_classes = int(checkpoint.get("num_classes", len(class_names)))
    model = CIFAR10CNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint, class_names


def create_test_dataloader(
    data_dir: Path,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> DataLoader:
    """Load ONLY the official 10,000-image CIFAR-10 test set with eval transforms."""
    raw_test_dataset = load_cifar10_split(data_dir, train=False, download=True)
    _, eval_transform = get_transforms()
    test_dataset = TransformedDataset(raw_test_dataset, eval_transform)
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


def run_evaluation(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model in eval/no_grad mode and return (loss, y_true, y_pred)."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    progress = tqdm(test_loader, desc="Evaluating [Test]", unit="batch")
    with torch.no_grad():
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            all_targets.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

            progress.set_postfix(loss=f"{running_loss / total_samples:.4f}")

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    avg_loss = running_loss / total_samples
    return avg_loss, y_true, y_pred


def compute_metrics(
    test_loss: float,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...],
) -> tuple[dict[str, object], np.ndarray, str]:
    """Compute test metrics, confusion matrix, and classification report."""
    test_accuracy = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    metrics: dict[str, object] = {
        "test_loss": float(test_loss),
        "test_accuracy": test_accuracy,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }
    return metrics, cm, report_text


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: tuple[str, ...],
    test_accuracy: float,
    figure_path: Path,
) -> None:
    """Render and save a labeled confusion matrix heatmap PNG."""
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title(
        f"CIFAR-10 Test Confusion Matrix (Accuracy: {test_accuracy * 100:.2f}%)",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_evaluation_report(
    report_payload: dict[str, object],
    report_path: Path,
) -> None:
    """Write structured evaluation metrics and metadata to JSON."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)


def print_evaluation_summary(
    report_payload: dict[str, object],
    report_text: str,
) -> None:
    """Print a clean, readable evaluation summary to stdout."""
    print("\n=== CIFAR-10 Test Evaluation Summary ===")
    print(f"Checkpoint:        {report_payload['checkpoint_path']}")
    print(f"Checkpoint epoch:  {report_payload['checkpoint_epoch']}")
    print(f"Device:            {report_payload['device']}")
    print(f"Test samples:      {report_payload['num_test_samples']:,}")
    print(f"Test Loss:         {report_payload['test_loss']:.4f}")
    print(
        f"Test Accuracy:     {report_payload['test_accuracy']:.4f} "
        f"({report_payload['test_accuracy'] * 100:.2f}%)"
    )
    print(
        f"Macro Avg (P/R/F1):    "
        f"{report_payload['precision_macro']:.4f} / "
        f"{report_payload['recall_macro']:.4f} / "
        f"{report_payload['f1_macro']:.4f}"
    )
    print(
        f"Weighted Avg (P/R/F1): "
        f"{report_payload['precision_weighted']:.4f} / "
        f"{report_payload['recall_weighted']:.4f} / "
        f"{report_payload['f1_weighted']:.4f}"
    )
    print("\nClassification Report:")
    print(report_text)
    print(f"Evaluation report saved: {report_payload['report_path']}")
    print(f"Confusion matrix saved:  {report_payload['figure_path']}")


def evaluate_model(config: EvalConfig) -> dict[str, object]:
    """Run full test-set evaluation and save JSON and PNG artifacts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint, class_names = load_checkpoint(config.checkpoint_path, device)
    test_loader = create_test_dataloader(
        config.data_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    num_test_samples = len(test_loader.dataset)
    if num_test_samples != 10_000:
        raise RuntimeError(
            f"Expected 10,000 official CIFAR-10 test samples, got {num_test_samples}."
        )

    criterion = nn.CrossEntropyLoss()
    test_loss, y_true, y_pred = run_evaluation(model, test_loader, criterion, device)
    metrics, cm, report_text = compute_metrics(test_loss, y_true, y_pred, class_names)

    save_confusion_matrix_plot(
        cm,
        class_names,
        float(metrics["test_accuracy"]),
        config.figure_path,
    )

    report_payload: dict[str, object] = {
        "dataset": "CIFAR-10 official test",
        "num_test_samples": num_test_samples,
        "class_names": list(class_names),
        "device": str(device),
        "checkpoint_path": str(config.checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "checkpoint_val_acc": checkpoint.get("val_acc"),
        "report_path": str(config.report_path),
        "figure_path": str(config.figure_path),
        **metrics,
    }
    save_evaluation_report(report_payload, config.report_path)
    print_evaluation_summary(report_payload, report_text)
    return report_payload


def parse_args(argv: list[str] | None = None) -> EvalConfig:
    """Parse optional CLI overrides into an EvalConfig instance."""
    parser = argparse.ArgumentParser(description="Evaluate trained CIFAR10CNN on test set.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to the trained model checkpoint.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Mini-batch size for test evaluation.",
    )
    args = parser.parse_args(argv)
    return EvalConfig(checkpoint_path=args.checkpoint, batch_size=args.batch_size)


def main() -> int:
    """CLI entry point for CIFAR-10 CNN test evaluation."""
    config = parse_args()
    try:
        evaluate_model(config)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
