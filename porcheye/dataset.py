"""Reading and writing clip sets: a `clips.jsonl` per split with frame paths relative to the dataset root."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from porcheye.schema import Clip

CLIPS_FILE = "clips.jsonl"


def write_clips(clips: Iterable[Clip], root: Path, split: str) -> Path:
    """Write `<root>/<split>/clips.jsonl`; frame paths must already be relative to `root`."""
    path = root / split / CLIPS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for clip in clips:
            if any(Path(frame.image).is_absolute() for frame in clip.frames):
                raise ValueError(f"clip {clip.id} has absolute frame paths; store them relative to the dataset root")
            handle.write(json.dumps(clip.to_json(), ensure_ascii=False) + "\n")
    return path


def write_splits(clips: Iterable[Clip], root: Path) -> dict[str, int]:
    """Write one `clips.jsonl` per split present in `clips`; returns the clip count per split."""
    by_split: dict[str, list[Clip]] = {}
    for clip in clips:
        by_split.setdefault(clip.split, []).append(clip)
    for split, selected in by_split.items():
        write_clips(sorted(selected, key=lambda clip: clip.id), root, split)
    return {split: len(selected) for split, selected in sorted(by_split.items())}


def _local_root(dataset: str, split: str) -> Path:
    candidate = Path(dataset)
    if candidate.exists():
        return candidate
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - only for a Hub dataset

    return Path(snapshot_download(dataset, repo_type="dataset", allow_patterns=[f"{split}/**"]))


def load_clips(dataset: str, split: str, limit: int | None = None) -> list[Clip]:
    """Clips of one split from a local dataset root or a public Hub dataset, with absolute frame paths."""
    root = _local_root(dataset, split)
    path = root / split / CLIPS_FILE
    if not path.exists():
        raise FileNotFoundError(f"no {CLIPS_FILE} for split {split!r} under {root}")
    clips = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and len(clips) >= limit:
                break
            clip = Clip.from_json(json.loads(line))
            frames = [
                replace(frame, image=str(root / frame.image), full=str(root / frame.full) if frame.full else None)
                for frame in clip.frames
            ]
            clips.append(replace(clip, frames=frames))
    return clips
