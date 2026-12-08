"""Configurable FordA Transformer experiment engine (Task 2).

One config dict fully describes a run. The default config is the official Keras
baseline; every modification is a key override. Runs are cached on disk by
(config hash, seed), so the search can be interrupted and resumed freely.

Protocol (identical for every run):
  * data: official FordA TRAIN/TEST files; TRAIN permuted with `seed`, last 20%
    held out as validation (exactly what Keras `validation_split=0.2` does);
  * training: up to `max_epochs`, EarlyStopping(val_loss, patience, restore best);
  * selection metrics live under record["val"]; test metrics under record["test"]
    are written for reporting only and are never read by the search driver.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import hashlib
import json
import math
import time
from pathlib import Path

import keras
from keras import layers, ops
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
import torch

from src.classification.baseline import load_forda
from src.common.utils import (
    RESULTS_DIR,
    get_environment_info,
    measure_inference_latency_ms,
    set_seed,
    ResourceGuard,
    wait_for_resources,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

RUNS_DIR = RESULTS_DIR / "search" / "runs"

# Official Keras example == this config.
BASE_CONFIG: dict = {
    # input tokenization
    "embed": "none",  # none | pointwise | conv | patch | convstem | stft | patch_stft
    "d_model": None,  # embedding width (None only for embed="none")
    "embed_kernel": 7,  # conv / convstem first kernel
    "patch_size": 16,  # patch / convstem token kernel
    "patch_stride": 8,
    "pos_encoding": "none",  # none | sinusoidal | learned
    # encoder
    "norm_layout": "official",  # official (LN on branch, then +res) | pre | post
    "head_size": 256,
    "num_heads": 4,
    "ff_dim": 4,
    "num_transformer_blocks": 4,
    "dropout": 0.25,
    # head
    "pooling": "gap",  # gap | gmp | gap_gmp | channels_first (pre-2024 page version)
    "mlp_units": [128],
    "mlp_dropout": 0.4,
    # optimisation
    "optimizer": "adam",  # adam | adamw
    "weight_decay": 0.0,
    "learning_rate": 1e-4,
    "lr_schedule": "constant",  # constant | plateau | warmup_cosine
    "label_smoothing": 0.0,
    "batch_size": 64,
    "max_epochs": 150,
    "early_stopping_patience": 10,
    # data
    "aug_shift": False,  # random circular time shift
    "aug_scale": 0.0,  # amplitude scale ~ U(1-a, 1+a)
    "aug_jitter": 0.0,  # additive N(0, sigma) noise
    "aug_flip": False,  # random sign flip
    "shuffle_labels": False,  # sanity control only
}


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def describe(cfg: dict) -> str:
    """Short human-readable diff against the official baseline."""
    diff = {k: v for k, v in cfg.items() if BASE_CONFIG.get(k) != v}
    return ", ".join(f"{k}={v}" for k, v in diff.items()) or "official baseline"


# --------------------------------------------------------------------------- layers
class TimeSeriesAugment(layers.Layer):
    """Training-only augmentation; identity at validation/test/inference time."""

    def __init__(self, shift=False, scale=0.0, jitter=0.0, flip=False, seed=0, **kwargs):
        super().__init__(**kwargs)
        self.shift, self.scale, self.jitter, self.flip = shift, scale, jitter, flip
        self.gen = keras.random.SeedGenerator(seed)

    def call(self, x, training=None):
        if not training:
            return x
        b, length = ops.shape(x)[0], x.shape[1]
        if self.shift:
            s = keras.random.randint((b, 1), 0, length, seed=self.gen)
            idx = (ops.arange(length)[None, :] + s) % length
            x = ops.take_along_axis(x, ops.expand_dims(idx, -1), axis=1)
        if self.scale:
            x = x * keras.random.uniform((b, 1, 1), 1 - self.scale, 1 + self.scale, seed=self.gen)
        if self.jitter:
            x = x + keras.random.normal(ops.shape(x), stddev=self.jitter, seed=self.gen)
        if self.flip:
            u = keras.random.uniform((b, 1, 1), seed=self.gen)
            x = x * ops.where(u < 0.5, -1.0, 1.0)
        return x


class STFTTokens(layers.Layer):
    """Log-magnitude short-time Fourier transform: one token per Hann-windowed frame.

    (batch, L, 1) -> (batch, n_frames, frame//2 + 1). Frames use the same size/stride
    as the patch tokenizer, so the two token streams align one-to-one.
    """

    def __init__(self, frame=32, stride=16, **kwargs):
        super().__init__(**kwargs)
        self.frame, self.stride = frame, stride

    def call(self, x):
        re, im = ops.stft(ops.squeeze(x, -1), sequence_length=self.frame, sequence_stride=self.stride,
                          fft_length=self.frame, window="hann", center=False)
        return ops.log(ops.sqrt(re * re + im * im) + 1e-3)

    def compute_output_shape(self, input_shape):
        n = (input_shape[1] - self.frame) // self.stride + 1
        return (input_shape[0], n, self.frame // 2 + 1)


class PositionalEncoding(layers.Layer):
    """Additive positional encoding: fixed sinusoidal or learned."""

    def __init__(self, kind="sinusoidal", **kwargs):
        super().__init__(**kwargs)
        self.kind = kind

    def build(self, input_shape):
        seq_len, dim = int(input_shape[1]), int(input_shape[2])
        if self.kind == "sinusoidal":
            pos = np.arange(seq_len)[:, None]
            i = np.arange(dim)[None, :]
            angle = pos / np.power(10000.0, (2 * (i // 2)) / dim)
            init = keras.initializers.Constant(
                np.where(i % 2 == 0, np.sin(angle), np.cos(angle)).astype("float32")
            )
            trainable = False
        else:
            init, trainable = keras.initializers.RandomNormal(stddev=0.02), True
        self.pe = self.add_weight(shape=(seq_len, dim), initializer=init, trainable=trainable, name="pe")

    def call(self, x):
        return x + self.pe


def encoder_block(x, cfg: dict):
    d = x.shape[-1]
    mha = layers.MultiHeadAttention(
        key_dim=cfg["head_size"], num_heads=cfg["num_heads"], dropout=cfg["dropout"]
    )

    def ffn(h):
        h = layers.Conv1D(cfg["ff_dim"], 1, activation="relu")(h)
        h = layers.Dropout(cfg["dropout"])(h)
        return layers.Conv1D(d, 1)(h)

    ln = lambda: layers.LayerNormalization(epsilon=1e-6)  # noqa: E731
    drop = lambda: layers.Dropout(cfg["dropout"])  # noqa: E731
    layout = cfg["norm_layout"]
    if layout == "official":  # norm the branch, never the residual stream
        res = ln()(drop()(mha(x, x))) + x
        return ln()(ffn(res)) + res
    if layout == "pre":  # x + f(LN(x))
        h = ln()(x)
        res = drop()(mha(h, h)) + x
        return ffn(ln()(res)) + res
    if layout == "post":  # LN(x + f(x)), original Transformer
        res = ln()(drop()(mha(x, x)) + x)
        return ln()(ffn(res) + res)
    raise ValueError(layout)


def build_model(cfg: dict, input_shape=(500, 1), n_classes: int = 2, seed: int = 0) -> keras.Model:
    inputs = keras.Input(shape=input_shape)
    x = inputs
    if cfg["aug_shift"] or cfg["aug_scale"] or cfg["aug_jitter"] or cfg["aug_flip"]:
        x = TimeSeriesAugment(
            cfg["aug_shift"], cfg["aug_scale"], cfg["aug_jitter"], cfg["aug_flip"], seed=seed
        )(x)

    d, embed = cfg["d_model"], cfg["embed"]
    if embed == "pointwise":
        x = layers.Conv1D(d, 1, name="embed")(x)
    elif embed == "conv":
        x = layers.Conv1D(d, cfg["embed_kernel"], padding="same", name="embed")(x)
    elif embed == "patch":
        x = layers.Conv1D(d, cfg["patch_size"], strides=cfg["patch_stride"], name="embed")(x)
    elif embed == "convstem":
        x = layers.Conv1D(d, cfg["embed_kernel"], padding="same")(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
        x = layers.Conv1D(d, cfg["patch_size"], strides=cfg["patch_stride"])(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
    elif embed == "stft":  # spectrogram tokens (audio-Transformer style)
        x = STFTTokens(cfg["patch_size"], cfg["patch_stride"])(x)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
        x = layers.Dense(d, name="embed")(x)
    elif embed == "patch_stft":  # waveform patch tokens + spectral tokens, fused per frame
        wave = layers.Conv1D(d, cfg["patch_size"], strides=cfg["patch_stride"])(x)
        spec = layers.LayerNormalization(epsilon=1e-6)(STFTTokens(cfg["patch_size"], cfg["patch_stride"])(x))
        x = layers.Dense(d, name="embed")(layers.Concatenate()([wave, spec]))
    elif embed != "none":
        raise ValueError(embed)

    if cfg["pos_encoding"] != "none":
        x = PositionalEncoding(cfg["pos_encoding"])(x)

    for _ in range(cfg["num_transformer_blocks"]):
        x = encoder_block(x, cfg)
    if cfg["norm_layout"] == "pre":
        x = layers.LayerNormalization(epsilon=1e-6)(x)

    if cfg["pooling"] == "gap":
        x = layers.GlobalAveragePooling1D()(x)
    elif cfg["pooling"] == "gmp":
        x = layers.GlobalMaxPooling1D()(x)
    elif cfg["pooling"] == "channels_first":
        # Pre-2024 keras.io version: averages over the CHANNEL axis, so the MLP head
        # receives the full (500,) per-timestep sequence instead of a pooled vector.
        x = layers.GlobalAveragePooling1D(data_format="channels_first")(x)
    elif cfg["pooling"] == "gap_gmp":
        x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    else:
        raise ValueError(cfg["pooling"])

    for units in cfg["mlp_units"]:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(cfg["mlp_dropout"])(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)


# --------------------------------------------------------------------------- run
def run_path(cfg: dict, seed: int) -> Path:
    return RUNS_DIR / f"{config_hash(cfg)}_s{seed}.json"


def load_run(cfg: dict, seed: int) -> dict | None:
    p = run_path(cfg, seed)
    return json.loads(p.read_text()) if p.exists() else None


def run(cfg: dict, seed: int = 42, tag: str = "", verbose: int = 2, save_weights_to: Path | None = None,
        fresh: bool = False) -> dict:
    """Train/evaluate one (config, seed); returns the cached record if it exists.

    With `fresh` (implied by `save_weights_to`), the run is always retrained and the run cache is
    left untouched: the caller compares the new record with the cached one. With
    `save_weights_to`, the trained weights are also saved there.
    """
    fresh = fresh or save_weights_to is not None
    full = {**BASE_CONFIG, **cfg}
    unknown = set(cfg) - set(BASE_CONFIG)
    if unknown:
        raise KeyError(f"unknown config keys: {unknown}")
    cached = load_run(full, seed)
    if cached is not None and not fresh:
        return cached

    wait_for_resources()  # shared machine: never start training into memory pressure
    set_seed(seed)
    x_train, y_train, x_test, y_test, n_classes = load_forda(seed=seed)
    split_at = int(math.floor(len(x_train) * 0.8))  # == keras validation_split=0.2
    x_tr, y_tr = x_train[:split_at], y_train[:split_at].copy()
    x_val, y_val = x_train[split_at:], y_train[split_at:]
    if full["shuffle_labels"]:
        y_tr = np.random.default_rng(seed + 1000).permutation(y_tr)

    model = build_model(full, x_train.shape[1:], n_classes, seed=seed)
    steps_per_epoch = math.ceil(len(x_tr) / full["batch_size"])
    lr = full["learning_rate"]
    if full["lr_schedule"] == "warmup_cosine":
        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0,
            decay_steps=steps_per_epoch * full["max_epochs"],
            warmup_target=full["learning_rate"],
            warmup_steps=steps_per_epoch * 5,
        )
    if full["optimizer"] == "adamw":
        opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=full["weight_decay"])
    else:
        opt = keras.optimizers.Adam(learning_rate=lr)

    if full["label_smoothing"]:
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=full["label_smoothing"])
        to_target = lambda y: keras.utils.to_categorical(y, n_classes)  # noqa: E731
        acc_metric = keras.metrics.CategoricalAccuracy(name="acc")
    else:
        loss = keras.losses.SparseCategoricalCrossentropy()
        to_target = lambda y: y  # noqa: E731
        acc_metric = keras.metrics.SparseCategoricalAccuracy(name="acc")
    model.compile(loss=loss, optimizer=opt, metrics=[acc_metric])

    callbacks = [
        keras.callbacks.EarlyStopping(patience=full["early_stopping_patience"], restore_best_weights=True)
    ]
    callbacks.append(ResourceGuard())  # yield to other jobs under memory pressure
    if full["lr_schedule"] == "plateau":
        callbacks.append(keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6))

    t0 = time.perf_counter()
    history = model.fit(
        x_tr,
        to_target(y_tr),
        validation_data=(x_val, to_target(y_val)),
        epochs=full["max_epochs"],
        batch_size=full["batch_size"],
        shuffle=True,
        callbacks=callbacks,
        verbose=verbose,
    )
    train_time = time.perf_counter() - t0

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best = int(np.argmin(hist["val_loss"]))

    val_prob = model.predict(x_val, batch_size=256, verbose=0)
    test_prob = model.predict(x_test, batch_size=256, verbose=0)
    val_pred, test_pred = val_prob.argmax(1), test_prob.argmax(1)

    record = {
        "hash": config_hash(full),
        "seed": seed,
        "tag": tag,
        "label": describe(full),
        "config": full,
        "environment": get_environment_info(),
        "params": int(model.count_params()),
        "train": {
            "epochs_run": len(hist["loss"]),
            "best_epoch": best + 1,
            "train_time_sec": train_time,
            "sec_per_epoch": train_time / len(hist["loss"]),
            "train_acc_at_best": hist["acc"][best],
            "inference_ms_per_sample": measure_inference_latency_ms(model, x_test[:64]),
        },
        "val": {
            "acc": float(accuracy_score(y_val, val_pred)),
            "loss": hist["val_loss"][best],
            "n": int(len(y_val)),
        },
        # reporting only -- never used for selection
        "test": {
            "acc": float(accuracy_score(y_test, test_pred)),
            "macro_f1": float(f1_score(y_test, test_pred, average="macro")),
            "roc_auc": float(roc_auc_score(y_test, test_prob[:, 1])),
            "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
            "pred": test_pred.astype(int).tolist(),
        },
        "history": hist,
    }
    if save_weights_to is not None:
        Path(save_weights_to).parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(str(save_weights_to))
    if fresh:
        return record
    path = run_path(full, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic: a crash mid-write must not leave a truncated file that later counts as cached.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, path)
    print(
        f"[run] {record['hash']} s{seed} {tag} | {record['label']} | params={record['params']:,} "
        f"ep={len(hist['loss'])} {train_time:.0f}s | val_acc={record['val']['acc']:.4f}",
        flush=True,
    )
    return record
