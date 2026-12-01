"""Keras model architectures and tf.data dataset builders for DriveGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from config import SEED


def make_tf_dataset(
    df: pd.DataFrame,
    img_size: Tuple[int, int],
    batch_size: int = 32,
    shuffle: bool = False,
    augment: bool = False,
    allow_horizontal_flip: bool = True,
) -> tf.data.Dataset:
    """Create a performant tf.data.Dataset from a split manifest DataFrame."""
    filepaths = df["filepath"].astype(str).tolist()
    labels = df["label_idx"].astype(np.int32).tolist()

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(filepaths), 4096), seed=SEED, reshuffle_each_iteration=True)

    target_h, target_w = img_size[1], img_size[0]

    def _load(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [target_h, target_w])
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        aug_layers = [
            tf.keras.layers.RandomBrightness(0.15, value_range=(0.0, 1.0)),
            tf.keras.layers.RandomContrast(0.15),
            tf.keras.layers.RandomRotation(0.06),
            tf.keras.layers.RandomZoom(0.08),
        ]
        if allow_horizontal_flip:
            aug_layers.insert(0, tf.keras.layers.RandomFlip("horizontal"))
        aug_seq = tf.keras.Sequential(aug_layers, name="data_augmentation")
        ds = ds.map(lambda x, y: (aug_seq(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_custom_cnn(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    name: str = "custom_cnn",
) -> tf.keras.Model:
    """Build a compact, regularized Custom CNN baseline suitable for CPU & Grad-CAM."""
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    x = tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False, name="conv_block1_1")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False, name="conv_block2_1")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(128, 3, padding="same", use_bias=False, name="conv_block3_1")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(192, 3, padding="same", use_bias=False, name="conv_last")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)


def build_mobilenetv2(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    name: str = "mobilenetv2",
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build MobileNetV2 transfer-learning model with [0,1] -> [-1,1] rescaling."""
    inputs = tf.keras.Input(shape=input_shape, name="input_image")
    # MobileNetV2 expects [-1, 1] inputs
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")(inputs)
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=name)
    return model, base_model


def make_callbacks(checkpoint_path: Path, patience_stop: int = 5) -> List[tf.keras.callbacks.Callback]:
    """Standard ModelCheckpoint, EarlyStopping, and ReduceLROnPlateau callbacks."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience_stop,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def merge_histories(h1: Dict[str, List[float]], h2: Optional[Dict[str, List[float]]] = None) -> Dict[str, List[float]]:
    """Merge phase-1 feature extraction and phase-2 fine-tuning Keras histories."""
    merged: Dict[str, List[float]] = {k: [float(v) for v in vals] for k, vals in h1.items()}
    if h2:
        for k, vals in h2.items():
            merged.setdefault(k, []).extend(float(v) for v in vals)
    return merged
