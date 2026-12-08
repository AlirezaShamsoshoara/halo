"""Choosing keyframe times for a clip and turning frames into small JPEGs."""

from __future__ import annotations

import io
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

from PIL import Image

from porcheye.schema import Event


def _spread(times: Sequence[float], count: int) -> list[float]:
    if count >= len(times):
        return list(times)
    if count == 1:
        return [times[len(times) // 2]]
    step = (len(times) - 1) / (count - 1)
    return [times[round(index * step)] for index in range(count)]


def _dedupe(times: Iterable[float], min_gap: float) -> list[float]:
    kept: list[float] = []
    for time in sorted(times):
        if not kept or time - kept[-1] >= min_gap:
            kept.append(time)
    return kept


def select_times(start: float, end: float, events: Sequence[Event], count: int, min_gap: float = 1.0) -> list[float]:
    """Keyframe times in [start, end]: each event's start and end first, then a uniform fill."""
    return select_anchor_times(start, end, [t for event in events for t in (event.start, event.end)], count, min_gap)


def select_anchor_times(
    start: float, end: float, anchors: Iterable[float], count: int, min_gap: float = 1.0
) -> list[float]:
    """Keyframe times in [start, end]: the anchors first, then the widest gaps split until `count` is reached.

    Anchors are the moments the model has to see (event boundaries), so they always win a slot over
    the fill; when there are more anchors than slots, they are thinned evenly. Times closer than
    `min_gap` seconds collapse into one.
    """
    if end < start:
        raise ValueError("window ends before it starts")
    if count < 1:
        raise ValueError("count must be at least 1")
    clamp = lambda t: min(max(t, start), end)  # noqa: E731
    anchors = _spread(_dedupe((clamp(t) for t in anchors), min_gap), count)
    chosen = sorted(set(anchors))
    while len(chosen) < count:
        missing_bounds = [bound for bound in (start, end) if bound not in chosen]
        if missing_bounds:
            chosen = sorted({*chosen, missing_bounds[0]})
            continue
        gaps = list(zip(chosen, chosen[1:], strict=False))
        if not gaps:
            break
        left, right = max(gaps, key=lambda gap: gap[1] - gap[0])
        if right - left < 2 * min_gap:
            break
        chosen = sorted({*chosen, (left + right) / 2})
    return chosen


def to_jpeg(image: Image.Image, max_side: int = 768, quality: int = 90) -> bytes:
    """RGB JPEG bytes, downscaled so the longest side is at most `max_side`."""
    rgb = image.convert("RGB")
    scale = max_side / max(rgb.size)
    if scale < 1:
        rgb = rgb.resize(
            (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.Resampling.LANCZOS
        )
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def extract_frames(video: Path, offsets: Sequence[float], out_dir: Path, max_side: int = 768) -> list[Path]:
    """Grab one JPEG per offset (seconds from the start of the video) with ffmpeg.

    Needs an ffmpeg binary, so it runs on the data-processing hosts, never in the eval.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2"
    paths = []
    for index, offset in enumerate(offsets):
        path = out_dir / f"{index:03d}.jpg"
        command = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(offset, 0.0):.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-vf",
            scale,
            "-q:v",
            "3",
            str(path),
        ]
        subprocess.run(command, check=True)
        if not path.exists():
            raise RuntimeError(f"ffmpeg wrote no frame at {offset:.3f}s of {video}")
        paths.append(path)
    return paths
