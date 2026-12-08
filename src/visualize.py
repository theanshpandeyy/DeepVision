"""Training and evaluation visualization utilities for CIFAR-10 CNN results."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Use headless Agg backend for non-interactive PNG export.

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from src.dataset import PROJECT_ROOT

DEFAULT_HISTORY_PATH = PROJECT_ROOT / "outputs" / "reports" / "training_history.json"
DEFAULT_EVAL_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "evaluation_report.json"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

DEFAULT_LOSS_FIG_PATH = DEFAULT_FIGURES_DIR / "training_loss.png"
DEFAULT_ACCURACY_FIG_PATH = DEFAULT_FIGURES_DIR / "training_accuracy.png"
DEFAULT_F1_FIG_PATH = DEFAULT_FIGURES_DIR / "classwise_f1_score.png"

FIGURE_DPI = 300


@dataclass(frozen=True)
class VisualizeConfig:
    """Input JSON paths and output figure paths for visualization."""

    history_path: Path = DEFAULT_HISTORY_PATH
    eval_report_path: Path = DEFAULT_EVAL_REPORT_PATH
    loss_fig_path: Path = DEFAULT_LOSS_FIG_PATH
    accuracy_fig_path: Path = DEFAULT_ACCURACY_FIG_PATH
    f1_fig_path: Path = DEFAULT_F1_FIG_PATH


def load_json_report(report_path: Path) -> dict[str, Any]:
    """Load and validate a JSON report file into a dictionary."""
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Report file not found at '{report_path}'. "
            "Ensure Phase 4 training and Phase 5 evaluation have been completed."
        )

    try:
        with report_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Malformed JSON in '{report_path}' (line {exc.lineno}, col {exc.colno}): {exc.msg}"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Unable to read '{report_path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in '{report_path}', got {type(data).__name__}."
        )
    return data


def _extract_numeric_series(
    payload: dict[str, Any],
    key: str,
    expected_length: int | None = None,
) -> list[float]:
    """Validate and extract a non-empty list of finite numbers from a report."""
    if key not in payload:
        raise KeyError(f"Missing required metric key '{key}' in JSON report.")

    values = payload[key]
    if not isinstance(values, list) or not values:
        raise ValueError(f"Metric '{key}' must be a non-empty list.")

    parsed: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Metric '{key}' contains non-numeric entry: {item!r}.")
        parsed.append(float(item))

    if expected_length is not None and len(parsed) != expected_length:
        raise ValueError(
            f"Metric '{key}' length ({len(parsed)}) does not match expected ({expected_length})."
        )
    return parsed


def _plot_epoch_curves(
    epochs: list[int],
    train_values: list[float],
    val_values: list[float],
    *,
    best_epoch: int | None,
    best_value_fmt: str = ".4f",
    best_value_suffix: str = "",
    title: str,
    ylabel: str,
    train_label: str,
    val_label: str,
    output_path: Path,
) -> Path:
    """Render a two-curve epoch progression figure at 300 DPI."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(
        epochs,
        train_values,
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        color="#1f77b4",
        label=train_label,
    )
    ax.plot(
        epochs,
        val_values,
        marker="s",
        markersize=4.5,
        linewidth=2.0,
        color="#d95f02",
        label=val_label,
    )

    if best_epoch is not None and best_epoch in epochs:
        best_idx = epochs.index(best_epoch)
        ax.axvline(
            best_epoch,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.3,
            alpha=0.85,
            label=(
                f"Best Checkpoint (Epoch {best_epoch}: "
                f"{val_values[best_idx]:{best_value_fmt}}{best_value_suffix})"
            ),
        )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def _extract_history_epochs(history: dict[str, Any]) -> list[int]:
    """Extract and validate integer epoch numbers from training history."""
    raw_epochs = _extract_numeric_series(history, "epochs")
    return [int(ep) for ep in raw_epochs]


def plot_training_loss(
    history: dict[str, Any],
    output_path: Path = DEFAULT_LOSS_FIG_PATH,
) -> Path:
    """Plot training and validation loss curves across epochs."""
    epochs = _extract_history_epochs(history)
    train_loss = _extract_numeric_series(history, "train_loss", len(epochs))
    val_loss = _extract_numeric_series(history, "val_loss", len(epochs))
    best_epoch = history.get("best_epoch")
    resolved_best = int(best_epoch) if isinstance(best_epoch, int) else None

    return _plot_epoch_curves(
        epochs,
        train_loss,
        val_loss,
        best_epoch=resolved_best,
        best_value_fmt=".4f",
        title="CIFAR-10 CNN Training vs. Validation Loss",
        ylabel="Cross-Entropy Loss",
        train_label="Training Loss",
        val_label="Validation Loss",
        output_path=output_path,
    )


def plot_training_accuracy(
    history: dict[str, Any],
    output_path: Path = DEFAULT_ACCURACY_FIG_PATH,
) -> Path:
    """Plot training and validation accuracy (%) curves across epochs."""
    epochs = _extract_history_epochs(history)
    train_acc_pct = [
        val * 100.0 for val in _extract_numeric_series(history, "train_acc", len(epochs))
    ]
    val_acc_pct = [
        val * 100.0 for val in _extract_numeric_series(history, "val_acc", len(epochs))
    ]
    best_epoch = history.get("best_epoch")
    resolved_best = int(best_epoch) if isinstance(best_epoch, int) else None

    return _plot_epoch_curves(
        epochs,
        train_acc_pct,
        val_acc_pct,
        best_epoch=resolved_best,
        best_value_fmt=".2f",
        best_value_suffix="%",
        title="CIFAR-10 CNN Training vs. Validation Accuracy",
        ylabel="Accuracy (%)",
        train_label="Training Accuracy",
        val_label="Validation Accuracy",
        output_path=output_path,
    )


def plot_classwise_f1(
    evaluation_report: dict[str, Any],
    output_path: Path = DEFAULT_F1_FIG_PATH,
) -> Path:
    """Plot per-class F1 scores for all 10 CIFAR-10 classes from evaluation JSON."""
    class_names = evaluation_report.get("class_names")
    clf_report = evaluation_report.get("classification_report")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("Missing or invalid 'class_names' list in evaluation report.")
    if not isinstance(clf_report, dict):
        raise ValueError("Missing or invalid 'classification_report' dict in evaluation report.")

    f1_scores: list[float] = []
    for class_name in class_names:
        if class_name not in clf_report or not isinstance(clf_report[class_name], dict):
            raise KeyError(
                f"Class '{class_name}' missing from 'classification_report'."
            )
        score = clf_report[class_name].get("f1-score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(
                f"Invalid 'f1-score' for class '{class_name}': {score!r}."
            )
        f1_scores.append(float(score))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x_positions = list(range(len(class_names)))
    bars = ax.bar(
        x_positions,
        f1_scores,
        width=0.65,
        color="#2b6cb0",
        edgecolor="#1a365d",
        linewidth=0.8,
        zorder=3,
    )

    for bar, score in zip(bars, f1_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            score + 0.015,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="semibold",
        )

    macro_f1 = evaluation_report.get("f1_macro")
    if isinstance(macro_f1, (int, float)) and not isinstance(macro_f1, bool):
        ax.axhline(
            float(macro_f1),
            color="#d95f02",
            linestyle="--",
            linewidth=1.5,
            zorder=4,
            label=f"Macro Avg F1 ({float(macro_f1):.4f})",
        )
        ax.legend(frameon=True, fontsize=9.5, loc="lower right")

    ax.set_title(
        "CIFAR-10 Test Class-wise F1 Scores",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("CIFAR-10 Class", fontsize=11)
    ax.set_ylabel("F1-Score", fontsize=11)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(class_names, rotation=25, ha="right", fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def generate_all_visualizations(config: VisualizeConfig) -> list[Path]:
    """Load training/evaluation JSON reports and generate all Phase 6 figures."""
    history = load_json_report(config.history_path)
    evaluation_report = load_json_report(config.eval_report_path)

    loss_path = plot_training_loss(history, config.loss_fig_path)
    acc_path = plot_training_accuracy(history, config.accuracy_fig_path)
    f1_path = plot_classwise_f1(evaluation_report, config.f1_fig_path)
    return [loss_path, acc_path, f1_path]


def parse_args(argv: list[str] | None = None) -> VisualizeConfig:
    """Parse optional CLI paths into a VisualizeConfig instance."""
    parser = argparse.ArgumentParser(
        description="Generate training and evaluation plots from JSON reports."
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=DEFAULT_HISTORY_PATH,
        help="Path to training_history.json.",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=DEFAULT_EVAL_REPORT_PATH,
        help="Path to evaluation_report.json.",
    )
    args = parser.parse_args(argv)
    return VisualizeConfig(history_path=args.history, eval_report_path=args.evaluation)


def main() -> int:
    """CLI entry point for generating Phase 6 visualizations."""
    config = parse_args()
    try:
        generated_paths = generate_all_visualizations(config)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Generated Phase 6 visualization figures (300 DPI):")
    for path in generated_paths:
        size_bytes = path.stat().st_size
        print(f"  - {path} ({size_bytes:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
