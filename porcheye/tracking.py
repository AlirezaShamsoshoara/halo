"""Weights & Biases logging for PorchEye jobs: one project, one run per job, and nothing without an API key.

The eval command stays runnable with no token (the judges rerun it offline); a job that asks for logging and has
no key fails instead of running unlogged.
"""

from __future__ import annotations

import os
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from porcheye.schema import Clip, format_clock

PROJECT = "porcheye"


def start_run(job_type: str, name: str, config: Mapping[str, Any]) -> Any:
    """A W&B run in `PROJECT`; raises when WANDB_API_KEY is unset, since a run asked for must not go unlogged."""
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError(f"W&B logging was asked for ({job_type} {name}) but WANDB_API_KEY is unset")
    import wandb  # noqa: PLC0415 - optional: the offline eval never imports it

    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", PROJECT), job_type=job_type, name=name, config=dict(config)
    )


def flat_scalars(report: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """Every number in a nested report, keyed by its path (`overall/f1`, `by_source/cct/recall`)."""
    out: dict[str, float] = {}
    for key, value in report.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flat_scalars(value, f"{path}/"))
        elif isinstance(value, bool):
            out[path] = float(value)
        elif isinstance(value, int | float):
            out[path] = value
    return out


def table(run: Any, key: str, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    import wandb  # noqa: PLC0415

    run.log({key: wandb.Table(columns=list(columns), data=[list(row) for row in rows])})


def strip(images: Sequence[Image.Image], height: int = 160) -> Image.Image:
    """The images side by side at one height, as one picture for a table cell."""
    scaled = [
        image.convert("RGB").resize((max(1, round(image.width * height / image.height)), height)) for image in images
    ]
    out = Image.new("RGB", (sum(image.width for image in scaled) + 4 * (len(scaled) - 1), height), "white")
    x = 0
    for image in scaled:
        out.paste(image, (x, 0))
        x += image.width + 4
    return out


def picture(image: Image.Image, caption: str = "") -> Any:
    import wandb  # noqa: PLC0415

    return wandb.Image(image, caption=caption)


def log_dataset(
    job_type: str, name: str, summary: Mapping[str, Any], clips: Sequence[Clip], root: Path, examples: int = 12
) -> None:
    """One W&B run for a data job: its counts, events per type and split, and a seeded sample of clips with
    their frames and ground truth. `root` is where the clips' relative frame paths start."""
    run = start_run(job_type, name, {"summary": dict(summary)})
    run.summary.update(flat_scalars(summary))
    by_type = Counter((clip.split, event.type) for clip in clips for event in clip.events)
    table(
        run, "events", ["split", "type", "count"], [[split, kind, n] for (split, kind), n in sorted(by_type.items())]
    )
    rows = []
    for clip in random.Random(0).sample(list(clips), min(examples, len(clips))):
        frames = [Image.open(root / frame.image) for frame in sorted(clip.frames, key=lambda frame: frame.time)]
        gold = (
            "\n".join(f"{format_clock(e.start)} {e.type}" for e in sorted(clip.events, key=lambda e: e.start))
            or "(none)"
        )
        rows.append([clip.id, clip.split, clip.source, picture(strip(frames)), gold])
    table(run, "examples", ["id", "split", "source", "frames", "events"], rows)
    run.finish()
