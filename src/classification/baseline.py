"""Task 1A: Reproduce the official Keras Transformer baseline on FordA."""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
from pathlib import Path
import time

import keras
from keras import layers
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from src.common.plotting import plot_classification_history, plot_confusion_matrix
from src.common.utils import (
    DATA_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    get_environment_info,
    measure_inference_latency_ms,
    save_json,
    set_seed,
)


def readucr(filename: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a UCR TSV dataset file into (features, integer_labels)."""
    data = np.loadtxt(filename, delimiter="\t")
    y = data[:, 0]
    x = data[:, 1:]
    return x, y.astype(np.int64)


def load_forda(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load local FordA train/test splits matching the official Keras preprocessing."""
    ford_dir = DATA_DIR / "ford_a"
    x_train, y_train = readucr(ford_dir / "FordA_TRAIN.tsv")
    x_test, y_test = readucr(ford_dir / "FordA_TEST.tsv")

    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1)).astype(np.float32)
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1)).astype(np.float32)

    n_classes = len(np.unique(y_train))

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x_train))
    x_train = x_train[idx]
    y_train = y_train[idx]

    y_train[y_train == -1] = 0
    y_test[y_test == -1] = 0
    return x_train, y_train, x_test, y_test, n_classes


def transformer_encoder(
    inputs: keras.KerasTensor,
    head_size: int,
    num_heads: int,
    ff_dim: int,
    dropout: float = 0.0,
) -> keras.KerasTensor:
    """Official Keras Transformer encoder block."""
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(inputs, inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(res)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return x + res


def build_model(
    input_shape: tuple[int, ...],
    n_classes: int,
    head_size: int = 256,
    num_heads: int = 4,
    ff_dim: int = 4,
    num_transformer_blocks: int = 4,
    mlp_units: list[int] | None = None,
    dropout: float = 0.25,
    mlp_dropout: float = 0.4,
) -> keras.Model:
    """Build the official Keras time-series classification Transformer."""
    if mlp_units is None:
        mlp_units = [128]

    inputs = keras.Input(shape=input_shape)
    x = inputs
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = layers.GlobalAveragePooling1D(data_format="channels_last")(x)
    for dim in mlp_units:
        x = layers.Dense(dim, activation="relu")(x)
        x = layers.Dropout(mlp_dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def inspect_first_layernorm(model: keras.Model, sample_batch: np.ndarray) -> dict[str, float]:
    """Verify whether the first 1-channel LayerNormalization collapses to constant beta."""
    ln_layers = [layer for layer in model.layers if isinstance(layer, layers.LayerNormalization)]
    if not ln_layers:
        return {}
    first_ln = ln_layers[0]
    probe = keras.Model(inputs=model.input, outputs=first_ln.output)
    out = probe(sample_batch, training=False)
    out_np = out.detach().cpu().numpy() if hasattr(out, "detach") else np.asarray(out)
    beta = first_ln.get_weights()[1] if len(first_ln.get_weights()) > 1 else np.array([0.0])
    return {
        "first_layernorm_output_std": float(np.std(out_np)),
        "first_layernorm_output_mean": float(np.mean(out_np)),
        "first_layernorm_beta": float(beta.ravel()[0]),
        "first_layernorm_max_abs_diff_from_beta": float(np.max(np.abs(out_np - beta))),
    }


def run_baseline(seed: int = 42, epochs: int = 150, batch_size: int = 64) -> dict:
    """Train and evaluate the official FordA Transformer baseline."""
    set_seed(seed)
    x_train, y_train, x_test, y_test, n_classes = load_forda(seed=seed)

    model = build_model(
        input_shape=x_train.shape[1:],
        n_classes=n_classes,
        head_size=256,
        num_heads=4,
        ff_dim=4,
        num_transformer_blocks=4,
        mlp_units=[128],
        mlp_dropout=0.4,
        dropout=0.25,
    )

    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        metrics=["sparse_categorical_accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    ]

    t0 = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    train_time_sec = time.perf_counter() - t0

    eval_loss, eval_acc = model.evaluate(x_test, y_test, batch_size=batch_size, verbose=0)
    probs = model.predict(x_test, batch_size=batch_size, verbose=0)
    preds = np.argmax(probs, axis=1)

    cm = confusion_matrix(y_test, preds)
    _, counts = np.unique(y_test, return_counts=True)
    majority_acc = float(counts.max() / len(y_test))

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_epoch = int(np.argmin(hist["val_loss"])) + 1

    total_params = int(model.count_params())
    trainable_params = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    latency_ms = measure_inference_latency_ms(model, x_test[:64])
    ln_diag = inspect_first_layernorm(model, x_test[:16])

    results = {
        "task": "Task 1A - FordA Transformer Classification Baseline",
        "seed": seed,
        "environment": get_environment_info(),
        "config": {
            "head_size": 256,
            "num_heads": 4,
            "ff_dim": 4,
            "num_transformer_blocks": 4,
            "mlp_units": [128],
            "dropout": 0.25,
            "mlp_dropout": 0.4,
            "learning_rate": 1e-4,
            "batch_size": batch_size,
            "max_epochs": epochs,
            "validation_split": 0.2,
            "early_stopping_patience": 10,
        },
        "model_stats": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "inference_ms_per_sample": float(latency_ms),
        },
        "training": {
            "epochs_run": len(hist["loss"]),
            "best_epoch": best_epoch,
            "train_time_sec": float(train_time_sec),
            "best_val_loss": float(min(hist["val_loss"])),
            "best_val_accuracy": float(hist["val_sparse_categorical_accuracy"][best_epoch - 1]),
            "final_train_loss": float(hist["loss"][best_epoch - 1]),
            "final_train_accuracy": float(hist["sparse_categorical_accuracy"][best_epoch - 1]),
        },
        "test_metrics": {
            "test_loss": float(eval_loss),
            "test_accuracy": float(accuracy_score(y_test, preds)),
            "keras_eval_accuracy": float(eval_acc),
            "test_macro_f1": float(f1_score(y_test, preds, average="macro")),
            "test_roc_auc": float(roc_auc_score(y_test, probs[:, 1])),
            "majority_class_accuracy": majority_acc,
            "confusion_matrix": cm.tolist(),
        },
        "diagnostics": ln_diag,
        "history": hist,
    }

    metrics_path = METRICS_DIR / "task1_forda_baseline.json"
    save_json(results, metrics_path)

    plot_classification_history(
        hist,
        FIGURES_DIR / "task1_forda_baseline_curves.png",
        "Task 1A: FordA Transformer Baseline Training Curves",
    )
    plot_confusion_matrix(
        cm,
        ["Class -1\n(mapped 0)", "Class 1\n(mapped 1)"],
        FIGURES_DIR / "task1_forda_baseline_cm.png",
        f"FordA Baseline Confusion Matrix (Test Acc={results['test_metrics']['test_accuracy']:.4f})",
    )

    print("\n=== Task 1A Summary ===")
    print(f"Params: {total_params:,} | Epochs: {results['training']['epochs_run']} (best={best_epoch}) | Time: {train_time_sec:.2f}s")
    print(f"Best Val Acc: {results['training']['best_val_accuracy']:.4f} | Test Acc: {results['test_metrics']['test_accuracy']:.4f} | Macro-F1: {results['test_metrics']['test_macro_f1']:.4f} | ROC-AUC: {results['test_metrics']['test_roc_auc']:.4f}")
    print(f"LayerNorm diagnostic: {ln_diag}")
    print(f"Saved metrics -> {metrics_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 1A FordA Transformer baseline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    run_baseline(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
