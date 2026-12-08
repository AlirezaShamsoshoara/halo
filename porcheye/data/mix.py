"""Mixing clip sources into one training set and turning clips into Halo SFT records."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from porcheye.records import sft_rows
from porcheye.schema import Clip


def mix_train(
    sources: Mapping[str, Sequence[Clip]], weights: Mapping[str, float], total: int, seed: int
) -> list[Clip]:
    """A seeded draw of `total` training clips with each source's share set by `weights`.

    A source with fewer clips than its share gives all it has; the shortfall is not refilled from
    the others, so the reported mix stays the real one.
    """
    unknown = set(weights) - set(sources)
    if unknown:
        raise ValueError(f"weights for sources that are not loaded: {sorted(unknown)}")
    norm = sum(weights.values())
    rng = random.Random(seed)
    picked: list[Clip] = []
    for name in sorted(weights):
        pool = list(sources[name])
        want = min(len(pool), round(total * weights[name] / norm))
        picked.extend(rng.sample(pool, want))
    rng.shuffle(picked)
    return picked


def sft_records(clips: Iterable[Clip], max_questions: int = 2) -> list[dict[str, Any]]:
    """Rows for Halo: `messages` as JSON text (its content mixes strings and part lists) and `images` as paths."""
    out = []
    for clip in clips:
        for row in sft_rows(clip, max_questions):
            out.append(
                {
                    "id": row["id"],
                    "clip_id": row["clip_id"],
                    "source": row["source"],
                    "task": row["task"],
                    "messages": json.dumps(row["messages"], ensure_ascii=False),
                    "images": row["images"],
                }
            )
    return out
