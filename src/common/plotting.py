"""Non-interactive matplotlib plotting helpers for classification and forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_classification_history(
    history_dict: dict[str, Sequence[float]],
    save_path: Path,
    title: str,
) -> None:
    """Plot training and validation accuracy/loss curves side-by-side."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    acc_key = (
        "sparse_categorical_accuracy"
        if "sparse_categorical_accuracy" in history_dict
        else "accuracy"
    )
    val_acc_key = f"val_{acc_key}"

    axes[0].plot(epochs, history_dict[acc_key], label="Train Accuracy", linewidth=1.8)
    if val_acc_key in history_dict:
        axes[0].plot(
            epochs, history_dict[val_acc_key], label="Validation Accuracy", linewidth=1.8
        )
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history_dict["loss"], label="Train Loss", linewidth=1.8)
    if "val_loss" in history_dict:
        axes[1].plot(
            epochs, history_dict["val_loss"], label="Validation Loss", linewidth=1.8
        )
    axes[1].set_title("Cross-Entropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: Path,
    title: str,
    show_regions: bool = True,
) -> None:
    """Render an annotated confusion matrix heatmap."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.7), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks, labels=class_names)
    ax.set_yticks(ticks, labels=class_names)
    is_binary = show_regions and cm.shape == (2, 2)
    ax.set_xlabel("Predicted Label (Class 1 = positive)" if is_binary else "Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontsize=11, fontweight="bold")

    regions = (("TN", "FP"), ("FN", "TP"))
    row_totals = cm.sum(axis=1)
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            if is_binary:
                pct = (100.0 * cm[i, j] / row_totals[i]) if row_totals[i] > 0 else 0.0
                label = f"{regions[i][j]}\n{int(cm[i, j])} ({pct:.1f}%)"
                fontsize = 10.5
            else:
                label = f"{int(cm[i, j])}"
                fontsize = 12
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=fontsize,
                fontweight="bold",
                linespacing=1.35,
            )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_forecast_loss(
    history_dict: dict[str, Sequence[float]],
    save_path: Path,
    title: str,
) -> None:
    """Plot training and validation MSE loss for forecasting."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history_dict["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(epochs, history_dict["loss"], marker="o", label="Train MSE (norm)")
    if "val_loss" in history_dict:
        ax.plot(epochs, history_dict["val_loss"], marker="s", label="Validation MSE (norm)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (Normalized)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_forecast_samples(
    samples: Sequence[dict[str, Any]],
    delta_steps: int,
    save_path: Path,
    title: str,
) -> None:
    """Plot 5-panel temperature history, true +13h (official offset) value, LSTM prediction, and persistence."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = len(samples)
    fig, axes = plt.subplots(n_samples, 1, figsize=(10.5, 2.7 * n_samples), dpi=150)
    if n_samples == 1:
        axes = [axes]

    for ax, sample in zip(axes, samples):
        history = np.asarray(sample["history_degC"], dtype=float)
        y_true = float(sample["true_degC"])
        y_pred = float(sample["pred_degC"])
        y_pers = float(sample["persistence_degC"])
        time_steps = np.arange(-len(history) + 1, 1)

        ax.plot(time_steps, history, ".-", markersize=3, linewidth=1.2, label="History (120h)")
        ax.plot(delta_steps, y_true, "rx", markersize=9, markeredgewidth=2, label=f"True Future (+{delta_steps}h)")
        ax.plot(delta_steps, y_pred, "go", markersize=7, label="LSTM Prediction")
        ax.plot(delta_steps, y_pers, "k^", markersize=7, alpha=0.75, label="Persistence")

        err = y_pred - y_true
        ax.set_title(
            f"{sample.get('label', 'Sample')} | True={y_true:.2f} °C, "
            f"Pred={y_pred:.2f} °C (err={err:+.2f} °C)",
            fontsize=10,
        )
        ax.set_ylabel("Temp (°C)")
        ax.set_xlim([time_steps[0] - 2, delta_steps + 10])
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", ncol=4, fontsize=8)

    axes[-1].set_xlabel("Hourly Time Step Relative to Forecast Origin (t = 0)")
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
