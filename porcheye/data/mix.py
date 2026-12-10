"""Mixing clip sources into one training set and turning clips into Halo SFT records."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from porcheye.keyframes import to_jpeg
from porcheye.records import sft_rows
from porcheye.schema import Clip
from porcheye.zoom import CROP_SIDE, crop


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


def materialize_images(row: dict[str, Any], crop_dir: Path) -> list[str]:
    """The row's image paths, each zoom entry (`{"crop_of", "box"}`) cut from its frame into `crop_dir`."""
    paths = []
    for index, entry in enumerate(row["images"]):
        if isinstance(entry, str):
            paths.append(entry)
            continue
        out = crop_dir / f"{row['id'].replace(':', '_')}-{index:02d}.jpg"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(entry["crop_of"]) as frame:
                out.write_bytes(to_jpeg(crop(frame, tuple(entry["box"])), max_side=CROP_SIDE, quality=90))
        paths.append(str(out))
    return paths


def per_turn_rows(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each record once per assistant turn, cut after that turn and trained on it alone.

    Qwen3.5's template writes the empty `<think></think>` block only on the last assistant turn, and inference
    always opens a reply with it; an earlier turn such as a zoom request renders without it, so a row that trains
    it only there teaches a context the model never meets. The VLM path trains every assistant turn, so the full row
    still trains its earlier turns in that unseen context, which inference never reaches."""
    out = []
    for record in records:
        messages = json.loads(record["messages"])
        ends = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
        for turn, end in enumerate(ends):
            prefix = messages[: end + 1]
            shown = sum(
                part.get("type") == "image"
                for message in prefix
                if isinstance(message["content"], list)
                for part in message["content"]
            )
            last = turn == len(ends) - 1
            out.append(
                record
                | {
                    "id": record["id"] if last else f"{record['id']}:turn{turn}",
                    "messages": json.dumps(prefix, ensure_ascii=False),
                    "images": record["images"][:shown],
                }
            )
    return out


def sft_records(
    clips: Iterable[Clip], crop_dir: Path, max_questions: int = 2, zoom: bool = True
) -> list[dict[str, Any]]:
    """Rows for Halo: `messages` as JSON text (its content mixes strings and part lists) and `images` as paths,
    zoom crops written under `crop_dir`."""
    out = []
    for clip in clips:
        for row in sft_rows(clip, max_questions, zoom=zoom):
            out.append(
                {
                    "id": row["id"],
                    "clip_id": row["clip_id"],
                    "source": row["source"],
                    "task": row["task"],
                    "zooms": row["zooms"],
                    "messages": json.dumps(row["messages"], ensure_ascii=False),
                    "images": materialize_images(row, crop_dir),
                }
            )
    return out
