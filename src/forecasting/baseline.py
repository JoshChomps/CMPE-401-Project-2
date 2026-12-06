"""Task 1B: Reproduce the official Keras LSTM forecasting baseline on Jena Climate."""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
import time

import keras
import numpy as np
import pandas as pd

from src.common.plotting import plot_forecast_loss, plot_forecast_samples
from src.common.utils import (
    DATA_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    get_environment_info,
    measure_inference_latency_ms,
    save_json,
    set_seed,
)


SELECTED_FEATURES = [
    "p (mbar)",
    "T (degC)",
    "VPmax (mbar)",
    "VPdef (mbar)",
    "sh (g/kg)",
    "rho (g/m**3)",
    "wv (m/s)",
]
TEMP_FEATURE_IDX = 1


def load_jena_datasets(
    split_fraction: float = 0.715,
    step: int = 6,
    past: int = 720,
    future: int = 72,
    batch_size: int = 256,
) -> tuple[
    keras.utils.PyDataset | object,
    keras.utils.PyDataset | object,
    float,
    float,
    dict[str, int],
]:
    """Load Jena Climate and build official Keras train/validation window datasets."""
    csv_path = DATA_DIR / "jena_climate" / "jena_climate_2009_2016.csv"
    df = pd.read_csv(csv_path)

    train_split = int(split_fraction * int(df.shape[0]))
    features_df = df[SELECTED_FEATURES]
    raw_values = features_df.values.astype(np.float64)

    data_mean = raw_values[:train_split].mean(axis=0)
    data_std = raw_values[:train_split].std(axis=0)
    norm_values = ((raw_values - data_mean) / data_std).astype(np.float32)

    temp_mean = float(data_mean[TEMP_FEATURE_IDX])
    temp_std = float(data_std[TEMP_FEATURE_IDX])

    norm_df = pd.DataFrame(norm_values)
    train_data = norm_df.loc[0 : train_split - 1]
    val_data = norm_df.loc[train_split:]

    start = past + future
    end = start + train_split
    x_train = train_data[[i for i in range(len(SELECTED_FEATURES))]].values.astype(np.float32)
    y_train = norm_df.iloc[start:end][[TEMP_FEATURE_IDX]].values.astype(np.float32)

    sequence_length = int(past / step)

    dataset_train = keras.utils.timeseries_dataset_from_array(
        x_train,
        y_train,
        sequence_length=sequence_length,
        sampling_rate=step,
        batch_size=batch_size,
    )

    x_end = len(val_data) - past - future
    label_start = train_split + past + future
    x_val = val_data.iloc[:x_end][[i for i in range(len(SELECTED_FEATURES))]].values.astype(np.float32)
    y_val = norm_df.iloc[label_start:][[TEMP_FEATURE_IDX]].values.astype(np.float32)

    dataset_val = keras.utils.timeseries_dataset_from_array(
        x_val,
        y_val,
        sequence_length=sequence_length,
        sampling_rate=step,
        batch_size=batch_size,
    )

    stats = {
        "total_rows": int(df.shape[0]),
        "train_split_rows": int(train_split),
        "val_rows": int(len(val_data)),
        "sequence_length": int(sequence_length),
        "train_batches": int(len(dataset_train)),
        "val_batches": int(len(dataset_val)),
    }
    return dataset_train, dataset_val, temp_mean, temp_std, stats


def compute_regression_metrics(
    y_true_norm: np.ndarray,
    y_pred_norm: np.ndarray,
    temp_std: float,
) -> dict[str, float]:
    """Compute MSE/RMSE/MAE in both normalized and physical degrees Celsius."""
    err_norm = y_pred_norm - y_true_norm
    mse_norm = float(np.mean(err_norm ** 2))
    rmse_norm = float(np.sqrt(mse_norm))
    mae_norm = float(np.mean(np.abs(err_norm)))
    return {
        "mse_norm": mse_norm,
        "rmse_norm": rmse_norm,
        "mae_norm": mae_norm,
        "rmse_degC": rmse_norm * temp_std,
        "mae_degC": mae_norm * temp_std,
    }


def run_baseline(seed: int = 42, epochs: int = 10, batch_size: int = 256) -> dict:
    """Train and evaluate the official Jena Climate LSTM baseline."""
    set_seed(seed)
    learning_rate = 0.001
    step = 6
    past = 720
    future = 72

    dataset_train, dataset_val, temp_mean, temp_std, data_stats = load_jena_datasets(
        split_fraction=0.715,
        step=step,
        past=past,
        future=future,
        batch_size=batch_size,
    )

    for sample_x, sample_y in dataset_train.take(1):
        input_shape = (int(sample_x.shape[1]), int(sample_x.shape[2]))
        sample_batch_np = sample_x.numpy().astype(np.float32)

    inputs = keras.layers.Input(shape=input_shape)
    lstm_out = keras.layers.LSTM(32)(inputs)
    outputs = keras.layers.Dense(1)(lstm_out)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    model.summary()

    checkpoint_path = METRICS_DIR / "task1_jena_baseline.weights.h5"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    es_callback = keras.callbacks.EarlyStopping(
        monitor="val_loss", min_delta=0, patience=5
    )
    modelckpt_callback = keras.callbacks.ModelCheckpoint(
        monitor="val_loss",
        filepath=str(checkpoint_path),
        verbose=1,
        save_weights_only=True,
        save_best_only=True,
    )

    t0 = time.perf_counter()
    history = model.fit(
        dataset_train,
        epochs=epochs,
        validation_data=dataset_val,
        callbacks=[es_callback, modelckpt_callback],
        verbose=2,
    )
    train_time_sec = time.perf_counter() - t0

    # Reload best checkpoint before evaluation
    model.load_weights(str(checkpoint_path))

    # Full validation evaluation + non-ML persistence & 24h diurnal baselines
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    y_pers_list: list[np.ndarray] = []
    y_diurnal_list: list[np.ndarray] = []
    captured_windows: list[tuple[np.ndarray, float, float, float]] = []

    val_batches = list(dataset_val)
    sample_indices = np.linspace(0, len(val_batches) - 1, 5, dtype=int).tolist()
    sample_set = set(sample_indices)

    for b_idx, (bx, by) in enumerate(val_batches):
        bx_np = bx.numpy().astype(np.float32)
        by_np = by.numpy().astype(np.float32).reshape(-1)
        preds = model.predict(bx_np, verbose=0).reshape(-1)

        # Last observed input step is at offset 119*6 = 714 (13h before target at 792).
        pers = bx_np[:, -1, TEMP_FEATURE_IDX]
        # Offset 108*6 = 648 is 792 - 648 = 144 ten-minute steps (exact 24.0h) before target.
        diurnal = bx_np[:, -12, TEMP_FEATURE_IDX]

        y_true_list.append(by_np)
        y_pred_list.append(preds)
        y_pers_list.append(pers)
        y_diurnal_list.append(diurnal)

        if b_idx in sample_set:
            captured_windows.append(
                (
                    bx_np[0, :, TEMP_FEATURE_IDX] * temp_std + temp_mean,
                    float(by_np[0] * temp_std + temp_mean),
                    float(preds[0] * temp_std + temp_mean),
                    float(pers[0] * temp_std + temp_mean),
                )
            )

    y_true_norm = np.concatenate(y_true_list)
    y_pred_norm = np.concatenate(y_pred_list)
    y_pers_norm = np.concatenate(y_pers_list)
    y_diurnal_norm = np.concatenate(y_diurnal_list)

    lstm_metrics = compute_regression_metrics(y_true_norm, y_pred_norm, temp_std)
    pers_metrics = compute_regression_metrics(y_true_norm, y_pers_norm, temp_std)
    diurnal_metrics = compute_regression_metrics(y_true_norm, y_diurnal_norm, temp_std)

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_epoch = int(np.argmin(hist["val_loss"])) + 1
    total_params = int(model.count_params())
    trainable_params = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    latency_ms = measure_inference_latency_ms(model, sample_batch_np)

    results = {
        "task": "Task 1B - Jena Climate LSTM Forecasting Baseline",
        "seed": seed,
        "environment": get_environment_info(),
        "config": {
            "selected_features": SELECTED_FEATURES,
            "split_fraction": 0.715,
            "step": step,
            "past": past,
            "future": future,
            "sequence_length": data_stats["sequence_length"],
            "lstm_units": 32,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_epochs": epochs,
            "early_stopping_patience": 5,
        },
        "data_stats": {
            **data_stats,
            "val_samples_evaluated": int(len(y_true_norm)),
            "temp_mean_degC": temp_mean,
            "temp_std_degC": temp_std,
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
            "train_loss_at_best": float(hist["loss"][best_epoch - 1]),
        },
        "validation_metrics": {
            "lstm": lstm_metrics,
            "persistence_baseline": pers_metrics,
            "diurnal_24h_baseline": diurnal_metrics,
        },
        "history": hist,
    }

    metrics_path = METRICS_DIR / "task1_jena_baseline.json"
    save_json(results, metrics_path)

    plot_forecast_loss(
        hist,
        FIGURES_DIR / "task1_jena_baseline_loss.png",
        "Task 1B: Jena Climate LSTM Baseline Loss",
    )

    sample_dicts = [
        {
            "label": f"Val Batch {b_idx}",
            "history_degC": hist_deg,
            "true_degC": t_deg,
            "pred_degC": p_deg,
            "persistence_degC": pers_deg,
        }
        for b_idx, (hist_deg, t_deg, p_deg, pers_deg) in zip(sample_indices, captured_windows)
    ]
    plot_forecast_samples(
        sample_dicts,
        delta_steps=int((future + step) / step),
        save_path=FIGURES_DIR / "task1_jena_baseline_predictions.png",
        title="Task 1B: Jena Climate LSTM +13h Temperature Forecasts (Validation Set)",
    )

    print("\n=== Task 1B Summary ===")
    print(f"Params: {total_params:,} | Epochs: {results['training']['epochs_run']} (best={best_epoch}) | Time: {train_time_sec:.2f}s")
    print(f"LSTM Val        -> MSE(norm)={lstm_metrics['mse_norm']:.5f} | RMSE={lstm_metrics['rmse_degC']:.3f} °C | MAE={lstm_metrics['mae_degC']:.3f} °C")
    print(f"Persistence     -> MSE(norm)={pers_metrics['mse_norm']:.5f} | RMSE={pers_metrics['rmse_degC']:.3f} °C | MAE={pers_metrics['mae_degC']:.3f} °C")
    print(f"24h Diurnal     -> MSE(norm)={diurnal_metrics['mse_norm']:.5f} | RMSE={diurnal_metrics['rmse_degC']:.3f} °C | MAE={diurnal_metrics['mae_degC']:.3f} °C")
    print(f"Saved metrics -> {metrics_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 1B Jena Climate LSTM baseline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    run_baseline(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
