"""Camera-like variation for rendered frames: exposure jitter, sensor noise and night infrared."""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def jitter(image: Image.Image, rng: random.Random) -> Image.Image:
    """Small exposure, contrast and noise changes, so a static scene still differs frame to frame."""
    out = ImageEnhance.Brightness(image.convert("RGB")).enhance(rng.uniform(0.94, 1.06))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.95, 1.05))
    pixels = np.asarray(out, dtype=np.float32)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0.0, rng.uniform(1.0, 3.5), pixels.shape)
    return Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))


def infrared(image: Image.Image, rng: random.Random) -> Image.Image:
    """The grey, grainy, slightly soft look of a camera's night mode."""
    gray = ImageEnhance.Contrast(image.convert("L")).enhance(rng.uniform(1.2, 1.5))
    gray = gray.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    pixels = np.asarray(gray, dtype=np.float32)
    height, width = pixels.shape
    yy, xx = np.mgrid[0:height, 0:width]
    vignette = 1.0 - 0.35 * (((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2) / 2
    grain = np.random.default_rng(rng.randrange(2**32)).normal(0.0, rng.uniform(5.0, 9.0), pixels.shape)
    out = np.clip(pixels * vignette + grain, 0, 255).astype(np.uint8)
    return Image.fromarray(out).convert("RGB")
