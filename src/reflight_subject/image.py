"""Image loading and the small preprocessing helpers shared by the model wrappers."""

from __future__ import annotations

import os
from typing import Union

import numpy as np
from PIL import Image, ImageOps

ImageInput = Union[str, os.PathLike, Image.Image, np.ndarray]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_rgb(image: ImageInput) -> np.ndarray:
    """Return an HxWx3 uint8 RGB array with EXIF orientation applied.

    numpy input is assumed to already be RGB (HxWx3) or grayscale (HxW).
    """
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"expected HxWx3 RGB array, got shape {arr.shape}")
        arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as im:
            return _pil_to_rgb(im)
    if isinstance(image, Image.Image):
        return _pil_to_rgb(image)
    raise TypeError(f"unsupported image type: {type(image)!r}")


def load_working(
    image: ImageInput, max_side: int
) -> tuple[np.ndarray, tuple[int, int]]:
    """Load an image already downscaled to ``max_side`` (long edge) for analysis.

    Returns ``(rgb, (orig_width, orig_height))`` with EXIF orientation applied to both.
    JPEGs are decoded at reduced size via libjpeg's DCT scaling (``Image.draft``), so a
    12 MP photo never materialises at full resolution: far less time and memory.
    """
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as im:
            return _load_working_pil(im, max_side)
    if isinstance(image, Image.Image):
        return _load_working_pil(image.copy(), max_side)
    rgb = load_rgb(image)
    h, w = rgb.shape[:2]
    return downscale(rgb, max_side)[0], (w, h)


def _load_working_pil(
    im: Image.Image, max_side: int
) -> tuple[np.ndarray, tuple[int, int]]:
    w, h = im.size
    if im.getexif().get(_EXIF_ORIENTATION, 1) in (5, 6, 7, 8):  # rotated 90°: swap
        w, h = h, w
    if im.format == "JPEG":
        im.draft(
            "RGB", (max_side, max_side)
        )  # decodes at >= requested size, power-of-2 steps
    return downscale(_pil_to_rgb(im), max_side)[0], (w, h)


_EXIF_ORIENTATION = 0x0112


def _pil_to_rgb(im: Image.Image) -> np.ndarray:
    im = ImageOps.exif_transpose(im)
    return np.asarray(im.convert("RGB"))


def downscale(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Shrink so the longest side is <= max_side. Returns (image, scale) where
    original_coord = working_coord / scale."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1.0:
        return rgb, 1.0
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.BILINEAR)), scale


def resize(
    rgb: np.ndarray, size: tuple[int, int], resample=Image.BILINEAR
) -> np.ndarray:
    """Resize to exactly (width, height)."""
    return np.asarray(Image.fromarray(rgb).resize(size, resample))


def to_nchw(
    rgb: np.ndarray, mean: np.ndarray | None = None, std: np.ndarray | None = None
) -> np.ndarray:
    """uint8 HxWx3 -> float32 1x3xHxW in [0,1], optionally mean/std normalised."""
    x = rgb.astype(np.float32) / 255.0
    if mean is not None:
        x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
