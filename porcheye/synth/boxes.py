"""Where an edit drew something: the box around the pixels that changed between an image and its parent."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

DIFF_THRESHOLD = (
    40  # levels in the most-changed color channel, after a blur that keeps the edit model's faint global shifts out
)
MIN_REGION = 0.002  # changed regions smaller than this share of the image are noise


MOVED_SHARE = 0.35  # an object kept by an edit whose box changed this much was redrawn or moved


def changed_mask(edited: Image.Image, parent: Image.Image, width: int = 320) -> np.ndarray:
    """Where `edited` differs from `parent`, at `width` pixels across: the most-changed color channel, blurred so
    the edit model's faint global shifts stay out, then opened to drop specks."""
    size = (width, round(width * parent.height / parent.width))
    a = np.asarray(edited.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    b = np.asarray(parent.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    changed = ndimage.gaussian_filter(np.abs(a - b).max(axis=2), sigma=1.5) > DIFF_THRESHOLD
    return ndimage.binary_opening(changed, iterations=1)


def diff_box(edited: Image.Image, parent: Image.Image, width: int = 320) -> list[int] | None:
    """The 0-1000 box around every changed region of `edited` against `parent`, or None if nothing changed."""
    changed = changed_mask(edited, parent, width)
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


def moved_objects(edited: Image.Image, parent: Image.Image, kept: list[dict], width: int = 320) -> list[str]:
    """Labels of the objects an edit should have left alone whose boxes changed by `MOVED_SHARE` or more:
    the edit redrew or moved them, so frames before and after it would disagree."""
    changed = changed_mask(edited, parent, width)
    h, w = changed.shape
    moved = []
    for obj in kept:
        x0, y0, x1, y1 = obj["box"]
        region = changed[
            y0 * h // 1000 : max(y1 * h // 1000, y0 * h // 1000 + 1),
            x0 * w // 1000 : max(x1 * w // 1000, x0 * w // 1000 + 1),
        ]
        if region.size and region.mean() >= MOVED_SHARE:
            moved.append(obj["label"])
    return moved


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
