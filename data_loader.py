import os
from typing import List, Tuple

import cv2
import numpy as np
import tensorflow as tf

from preprocessing import full_preprocess


def load_yolo_annotation(label_path: str) -> np.ndarray:
    """
    Load YOLO txt (single car per image assumed).
    Format: class_id x_center y_center width height (all normalized).
    Returns bbox [x_c, y_c, w, h] or zeros if not found.
    """
    if not os.path.exists(label_path):
        return np.array([0.5, 0.5, 0.0, 0.0], dtype="float32")

    with open(label_path, "r") as f:
        lines = f.readlines()
    if not lines:
        return np.array([0.5, 0.5, 0.0, 0.0], dtype="float32")

    # take first line only (single object)
    parts = lines[0].strip().split()
    if len(parts) != 5:
        return np.array([0.5, 0.5, 0.0, 0.0], dtype="float32")

    _, x_c, y_c, w, h = map(float, parts)
    return np.array([x_c, y_c, w, h], dtype="float32")


def list_image_files(dir_path: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = []
    for f in os.listdir(dir_path):
        if os.path.splitext(f)[1].lower() in exts:
            files.append(os.path.join(dir_path, f))
    files.sort()
    return files


def build_tf_dataset(
    images_dir: str,
    labels_dir: str,
    img_size: int,
    batch_size: int,
    shuffle: bool = True,
    augment: bool = False,
    use_hist_eq: bool = False,
    gaussian_kernel: int = 5,
    median_kernel: int = 5,
) -> tf.data.Dataset:
    """
    Build a tf.data.Dataset yielding (image, target) where:
      image: (H, W, 3) float32 in [0,1]
      target: [x_c, y_c, w, h, class_id] with class_id=1 if car exists, 0 otherwise
    """
    image_paths = list_image_files(images_dir)
    label_paths = [
        os.path.join(labels_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
        for p in image_paths
    ]

    def _gen():
        for img_path, lbl_path in zip(image_paths, label_paths):
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue

            bbox = load_yolo_annotation(lbl_path)
            has_obj = 1.0 if bbox[2] > 0 and bbox[3] > 0 else 0.0

            img_norm, bbox_out, _ = full_preprocess(
                img_bgr,
                bbox,
                img_size=img_size,
                use_hist_eq=use_hist_eq,
                gaussian_kernel=gaussian_kernel,
                median_kernel=median_kernel,
                augment=augment,
            )

            target = np.concatenate([bbox_out, np.array([has_obj], dtype="float32")])
            yield img_norm.astype("float32"), target.astype("float32")

    output_sig = (
        tf.TensorSpec(shape=(img_size, img_size, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(5,), dtype=tf.float32),
    )

    ds = tf.data.Dataset.from_generator(_gen, output_signature=output_sig)
    if shuffle:
        ds = ds.shuffle(buffer_size=512)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds



