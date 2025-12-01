import cv2
import numpy as np
from typing import Tuple


def resize_and_crop(img: np.ndarray, target_size: int) -> np.ndarray:
    """Resize while keeping aspect ratio, then center-crop to square target_size."""
    h, w = img.shape[:2]
    scale = target_size / min(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h))
    h2, w2 = img_resized.shape[:2]

    top = max((h2 - target_size) // 2, 0)
    left = max((w2 - target_size) // 2, 0)
    img_cropped = img_resized[top: top + target_size, left: left + target_size]
    
    # Ensure exact size (handle edge cases where crop might be off by 1 pixel)
    if img_cropped.shape[0] != target_size or img_cropped.shape[1] != target_size:
        img_cropped = cv2.resize(img_cropped, (target_size, target_size))
    
    return img_cropped


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert to grayscale and stack to 3 channels so it fits RGB models."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray) if False else gray  # hist eq optional outside
    stacked = np.stack([gray, gray, gray], axis=-1)
    return stacked


def normalize(img: np.ndarray) -> np.ndarray:
    """Scale pixel values to [0,1]."""
    return img.astype("float32") / 255.0


def denoise(img: np.ndarray, gaussian_kernel: int = 5, median_kernel: int = 5) -> np.ndarray:
    """Apply Gaussian and median filtering to reduce noise."""
    if gaussian_kernel and gaussian_kernel > 1:
        img = cv2.GaussianBlur(img, (gaussian_kernel, gaussian_kernel), 0)
    if median_kernel and median_kernel > 1:
        img = cv2.medianBlur(img, median_kernel)
    return img


def hist_equalization_gray(img: np.ndarray) -> np.ndarray:
    """Apply histogram equalization on grayscale image, then stack to 3 channels."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    he = cv2.equalizeHist(gray)
    stacked = np.stack([he, he, he], axis=-1)
    return stacked


def augment_image(
    img: np.ndarray,
    bbox: np.ndarray,
    img_size: int,
    flip_prob: float = 0.5,
    max_rotation: float = 15.0,
    max_zoom: float = 0.1,
    max_brightness_delta: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply simple augmentations: horizontal flip, rotation, zoom, brightness.
    bbox is YOLO normalized [x_c, y_c, w, h] in [0,1].
    """
    x_c, y_c, w, h = bbox
    # horizontal flip
    if np.random.rand() < flip_prob:
        img = cv2.flip(img, 1)
        x_c = 1.0 - x_c

    # rotation (approximate: image rotation only, bbox kept same center)
    angle = np.random.uniform(-max_rotation, max_rotation)
    M = cv2.getRotationMatrix2D((img_size / 2, img_size / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (img_size, img_size), borderMode=cv2.BORDER_REFLECT)

    # zoom (simple center crop + resize back)
    zoom_factor = 1.0 + np.random.uniform(-max_zoom, max_zoom)
    if zoom_factor > 1.0:
        new_size = int(img_size / zoom_factor)
        start = (img_size - new_size) // 2
        img_zoom = img[start:start + new_size, start:start + new_size]
        img = cv2.resize(img_zoom, (img_size, img_size))

    # brightness
    delta = np.random.uniform(-max_brightness_delta, max_brightness_delta)
    img = np.clip(img.astype("float32") / 255.0 + delta, 0.0, 1.0) * 255.0
    img = img.astype("uint8")

    # Ensure exact size after all augmentations
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size))

    return img, np.array([x_c, y_c, w, h], dtype="float32")


def full_preprocess(
    img_bgr: np.ndarray,
    bbox: np.ndarray,
    img_size: int,
    use_hist_eq: bool = False,
    gaussian_kernel: int = 5,
    median_kernel: int = 5,
    augment: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Full pipeline: resize, crop, grayscale, noise reduction, (optional) hist eq, normalize, augment.

    Returns:
        img_norm: final preprocessed image (float32, [0,1])
        bbox_out: possibly augmented bbox
        img_vis: uint8 image suitable for visualization
    """
    img = resize_and_crop(img_bgr, img_size)

    # optional data augmentation (on color image first)
    bbox_out = np.array(bbox, dtype="float32")
    if augment:
        img, bbox_out = augment_image(img, bbox_out, img_size)

    # grayscale conversion
    if use_hist_eq:
        img = hist_equalization_gray(img)
    else:
        img = to_grayscale(img)

    # noise reduction
    img = denoise(img, gaussian_kernel=gaussian_kernel, median_kernel=median_kernel)

    # Final size check before normalization
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size))
    
    img_norm = normalize(img)
    img_vis = (img_norm * 255.0).astype("uint8")

    return img_norm, bbox_out, img_vis



