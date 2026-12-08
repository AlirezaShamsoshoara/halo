"""Where an edit drew something: the box around the pixels that changed between an image and its parent."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

DIFF_THRESHOLD = (
    40  # levels in the most-changed color channel, after a blur that keeps the edit model's faint global shifts out
)
MIN_REGION = 0.002  # changed regions smaller than this share of the image are noise


def diff_box(edited: Image.Image, parent: Image.Image, width: int = 320) -> list[int] | None:
    """The 0-1000 box around every changed region of `edited` against `parent`, or None if nothing changed."""
    size = (width, round(width * parent.height / parent.width))
    a = np.asarray(edited.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    b = np.asarray(parent.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    changed = ndimage.gaussian_filter(np.abs(a - b).max(axis=2), sigma=1.5) > DIFF_THRESHOLD
    changed = ndimage.binary_opening(changed, iterations=1)
    labels, count = ndimage.label(ndimage.binary_dilation(changed, iterations=2))
    if not count:
        return None
    areas = ndimage.sum(changed, labels, index=range(1, count + 1))
    keep = [index + 1 for index, area in enumerate(areas) if area / changed.size >= MIN_REGION]
    if not keep:
        return None
    ys, xs = np.nonzero(np.isin(labels, keep))
    h, w = changed.shape
    return [
        round(1000 * xs.min() / w),
        round(1000 * ys.min() / h),
        round(1000 * (xs.max() + 1) / w),
        round(1000 * (ys.max() + 1) / h),
    ]


def state_objects(
    state: tuple[str, ...],
    parents: dict[tuple[str, ...], tuple[str, ...]],
    boxes: dict[tuple[str, ...], list[int] | None],
) -> list[dict]:
    """The labeled boxes a rendered state shows: each item takes the box of the edit that first drew it on the
    way from the base scene to `state`; an item whose edit changed nothing visible gets no box."""
    objects = []
    current = state
    while current:
        parent = parents[current]
        box = boxes.get(current)
        if box is not None:
            objects.extend({"label": item, "box": box} for item in current if item not in parent)
        current = parent
    return sorted(objects, key=lambda obj: obj["label"])
