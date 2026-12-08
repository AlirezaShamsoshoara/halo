"""The zoom tool: the request the model writes, the crop that answers it, and where a demonstration zooms."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from PIL import Image

from porcheye.schema import Clip, find_json_payload, format_clock, parse_clock

MAX_ZOOMS = 2
CROP_SIDE = 512
SMALL_AREA = 0.04  # an object under this share of the frame is worth a closer look in a demonstration
ZOOM_INSTRUCTION = f"""You may look closer before answering. To zoom into one keyframe, reply with only:
{{"tool": "zoom", "time": "HH:MM:SS", "box": [x0, y0, x1, y1]}}
where time is a frame stamp and the box is in 0-1000 coordinates of that frame (x left to right, y top to bottom). The enlarged region comes back as an image, and you then answer as above or zoom again. Zoom at most {MAX_ZOOMS} times, and only when a detail is too small or dark to tell."""

_STAMP = re.compile(r"^\d{1,2}:\d{2}:\d{2}$")


@dataclass(frozen=True)
class ZoomRequest:
    time: str
    box: tuple[int, int, int, int]


def clamp_box(box: tuple[float, float, float, float], min_side: int = 40) -> tuple[int, int, int, int]:
    """A box inside [0, 1000] with its corners ordered and each side at least `min_side`."""
    x0, x1 = sorted((min(max(box[0], 0), 1000), min(max(box[2], 0), 1000)))
    y0, y1 = sorted((min(max(box[1], 0), 1000), min(max(box[3], 0), 1000)))
    for low, high, axis in ((x0, x1, "x"), (y0, y1, "y")):
        if high - low < min_side:
            middle = (low + high) / 2
            low, high = max(0, middle - min_side / 2), min(1000, middle + min_side / 2)
            if high - low < min_side:
                low, high = (0, min_side) if low == 0 else (1000 - min_side, 1000)
        if axis == "x":
            x0, x1 = low, high
        else:
            y0, y1 = low, high
    return round(x0), round(y0), round(x1), round(y1)


def expand_box(
    box: tuple[float, float, float, float], factor: float = 2.5, min_side: int = 200
) -> tuple[int, int, int, int]:
    """The box grown around its center by `factor`, at least `min_side` on each side, clamped to the frame."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half_w = max((box[2] - box[0]) * factor, min_side) / 2
    half_h = max((box[3] - box[1]) * factor, min_side) / 2
    return clamp_box((cx - half_w, cy - half_h, cx + half_w, cy + half_h), min_side=min_side)


def crop(image: Image.Image, box: tuple[int, int, int, int], side: int = CROP_SIDE) -> Image.Image:
    """The region of `box` (0-1000 coordinates), resized so its longer side is `side` pixels."""
    x0, y0, x1, y1 = clamp_box(box)
    width, height = image.size
    region = image.convert("RGB").crop(
        (x0 * width // 1000, y0 * height // 1000, max(x1 * width // 1000, 1), max(y1 * height // 1000, 1))
    )
    scale = side / max(region.size)
    return region.resize(
        (max(1, round(region.width * scale)), max(1, round(region.height * scale))), Image.Resampling.LANCZOS
    )


def parse_zoom(text: str) -> ZoomRequest | None:
    """The zoom request in a reply, or None when the reply is not one (an answer, or a malformed request)."""
    payload = find_json_payload(text)
    if isinstance(payload, str) or payload.get("tool") != "zoom" or "events" in payload:
        return None
    stamp, box = str(payload.get("time", "")).strip(), payload.get("box")
    if not _STAMP.match(stamp) or not isinstance(box, list) or len(box) != 4:
        return None
    try:
        parse_clock(stamp)
        values = tuple(float(value) for value in box)
    except (TypeError, ValueError):
        return None
    return ZoomRequest(stamp, clamp_box(values))


def request_text(request: ZoomRequest) -> str:
    return json.dumps({"tool": "zoom", "time": request.time, "box": list(request.box)})


def result_caption(request: ZoomRequest) -> str:
    return f"zoom of [{request.time}] box {list(request.box)}:"


def nearest_frame(clip: Clip, stamp: str) -> int | None:
    """Index of the keyframe whose stamp is `stamp`, or None when no keyframe has it."""
    target = parse_clock(stamp)
    for index, frame in enumerate(sorted(clip.frames, key=lambda frame: frame.time)):
        if parse_clock(format_clock(frame.time)) == target:
            return index
    return None


def demonstration_target(clip: Clip) -> ZoomRequest | None:
    """Where a demonstration zooms, or None when every labeled object is easy to see or none has a box.

    The target is the label whose largest box stays under `SMALL_AREA` of the frame, the smallest such label
    first, and the zoom goes to the frame that shows it largest.
    """
    largest: dict[str, tuple[float, float, tuple]] = {}
    for frame in clip.frames:
        for obj in frame.objects:
            x0, y0, x1, y1 = obj["box"]
            area = (x1 - x0) * (y1 - y0) / 1_000_000
            label = obj.get("label", "")
            if area > 0 and (label not in largest or area > largest[label][0]):
                largest[label] = (area, frame.time, tuple(obj["box"]))
    small = [(area, time, box) for area, time, box in largest.values() if area < SMALL_AREA]
    if not small:
        return None
    _, time, box = min(small)
    return ZoomRequest(format_clock(time), expand_box(box))
