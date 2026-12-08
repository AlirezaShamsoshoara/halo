"""Near-duplicate checks between splits: perceptual hashes of frames and n-grams of text."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

import numpy as np
from PIL import Image
from scipy.fft import dct

_BANDS = 8  # 8 bands of 8 bits: two hashes within 7 bits share at least one band exactly


def phash(image: Image.Image) -> int:
    """64-bit DCT perceptual hash."""
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    coefficients = dct(dct(gray, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].flatten()
    bits = coefficients > np.median(coefficients[1:])  # the DC term would skew the median
    return int("".join("1" if bit else "0" for bit in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def near_duplicate_pairs(
    left: Sequence[int], right: Sequence[int], max_distance: int = 6
) -> list[tuple[int, int, int]]:
    """(left index, right index, distance) for every pair within `max_distance` bits (at most 7)."""
    if max_distance >= _BANDS:
        raise ValueError(f"banding finds pairs within {_BANDS - 1} bits only")
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, value in enumerate(left):
        for band in range(_BANDS):
            buckets[(band, (value >> (8 * band)) & 0xFF)].append(index)
    pairs = set()
    for right_index, value in enumerate(right):
        candidates = set()
        for band in range(_BANDS):
            candidates.update(buckets.get((band, (value >> (8 * band)) & 0xFF), ()))
        for left_index in candidates:
            distance = hamming(left[left_index], value)
            if distance <= max_distance:
                pairs.add((left_index, right_index, distance))
    return sorted(pairs)


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}


def ngram_overlap(train_texts: Iterable[str], eval_texts: Sequence[str], n: int = 8) -> float:
    """Fraction of eval texts that share at least one word n-gram with any training text."""
    seen: set[tuple[str, ...]] = set()
    for text in train_texts:
        seen.update(_ngrams(text, n))
    if not eval_texts:
        return 0.0
    return sum(bool(_ngrams(text, n) & seen) for text in eval_texts) / len(eval_texts)
