"""Grad-CAM explainability for Keras CNN and nested transfer-learning models."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf


def _find_last_conv_target(model: tf.keras.Model) -> Tuple[Optional[tf.keras.Model], Optional[str]]:
    """Find the last 4D convolutional layer, handling nested backbones like MobileNetV2."""
    # First look top-level in reverse order
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sub in reversed(layer.layers):
                try:
                    shape = sub.output.shape
                except Exception:
                    continue
                if len(shape) == 4 and any(
                    k in sub.name.lower() for k in ("conv", "project", "out_relu", "depthwise")
                ):
                    return layer, sub.name
        try:
            shape = layer.output.shape
        except Exception:
            continue
        if len(shape) == 4 and "conv" in layer.name.lower():
            return None, layer.name
    return None, None


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    preprocessed_batch: np.ndarray,
    class_index: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """Compute a normalized [0, 1] Grad-CAM heatmap, predicted index, and confidence.

    Supports both flat CNNs and models wrapping a backbone submodel (e.g. MobileNetV2).
    """
    x_tensor = tf.convert_to_tensor(preprocessed_batch, dtype=tf.float32)
    nested_backbone, conv_layer_name = _find_last_conv_target(model)

    if conv_layer_name is None:
        preds = model(x_tensor, training=False).numpy()[0]
        pred_idx = int(np.argmax(preds)) if class_index is None else int(class_index)
        conf = float(preds[pred_idx]) if len(preds) > 1 else float(preds[0])
        h, w = preprocessed_batch.shape[1], preprocessed_batch.shape[2]
        return np.zeros((h, w), dtype=np.float32), pred_idx, conf

    if nested_backbone is None:
        conv_layer = model.get_layer(conv_layer_name)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x_tensor, training=False)
            if isinstance(preds, list):
                preds = preds[0]
            if preds.shape[-1] == 1:
                pred_idx = 0
                loss = preds[:, 0]
            else:
                pred_idx = int(tf.argmax(preds[0])) if class_index is None else int(class_index)
                loss = preds[:, pred_idx]
        grads = tape.gradient(loss, conv_out)
    else:
        # Trace through preprocessing layers before nested backbone, then backbone, then head
        backbone_idx = model.layers.index(nested_backbone)
        conv_layer = nested_backbone.get_layer(conv_layer_name)
        backbone_probe = tf.keras.Model(
            inputs=nested_backbone.inputs,
            outputs=[conv_layer.output, nested_backbone.output],
        )

        with tf.GradientTape() as tape:
            h_in = x_tensor
            for layer in model.layers[:backbone_idx]:
                h_in = layer(h_in, training=False)
            conv_out, backbone_out = backbone_probe(h_in, training=False)
            head_out = backbone_out
            for layer in model.layers[backbone_idx + 1 :]:
                head_out = layer(head_out, training=False)
            preds = head_out
            if preds.shape[-1] == 1:
                pred_idx = 0
                loss = preds[:, 0]
            else:
                pred_idx = int(tf.argmax(preds[0])) if class_index is None else int(class_index)
                loss = preds[:, pred_idx]
        grads = tape.gradient(loss, conv_out)

    preds_np = preds.numpy()[0]
    confidence = float(preds_np[pred_idx]) if len(preds_np) > 1 else float(preds_np[0])

    if grads is None:
        h, w = preprocessed_batch.shape[1], preprocessed_batch.shape[2]
        return np.zeros((h, w), dtype=np.float32), pred_idx, confidence

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_out[0]
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy().astype(np.float32), pred_idx, confidence


def overlay_gradcam(
    original_bgr: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (colored_heatmap_bgr, overlay_bgr) resized to original_bgr dimensions."""
    h, w = original_bgr.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h))
    hm_uint8 = np.uint8(255 * np.clip(hm_resized, 0.0, 1.0))
    colored = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_bgr, 1.0 - alpha, colored, alpha, 0)
    return colored, overlay
