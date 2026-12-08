"""Arrivals and departures from how many people a detector sees in each keyframe.

MEVA tracks a person only while an annotated activity lasts, so whether someone is still in view before or after
it has to come from the frames themselves.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from PIL import Image

from porcheye.schema import Clip, Event

PERSON_EVENTS = ("person_arrives", "person_leaves")
DETECTOR = "PekingU/rtdetr_r50vd"  # Apache-2.0, COCO classes
PERSON_SCORE = 0.4
MIN_PERSON_HEIGHT = 0.02  # a person shorter than this share of the frame is too far to count
TILE_SHARE = 0.6  # each of the four overlapping tiles spans this share of the frame on each axis
SAME_PERSON_IOU = 0.4


def fill_gaps(counts: Sequence[int]) -> list[int]:
    """Counts with a single-keyframe dropout (seen, missed, seen) filled in: detectors miss a person for a frame."""
    out = list(counts)
    for index in range(1, len(out) - 1):
        if out[index] == 0 and out[index - 1] > 0 and counts[index + 1] > 0:
            out[index] = min(out[index - 1], counts[index + 1])
    return out


def person_events(times: Sequence[float], counts: Sequence[int], zone: str | None = None) -> list[Event] | None:
    """The arrival and departure a keyframe sequence shows, or None when it cannot be read with confidence.

    One person at most may be in view, for one visit. A person absent from the first keyframe and seen later
    arrived at the first keyframe that shows them; one seen and absent from the last keyframe left at the last
    keyframe that shows them. A single missed keyframe is filled in first; a second visit, or two people at once,
    makes the clip unreadable.
    """
    if len(times) != len(counts):
        raise ValueError("one count per keyframe")
    filled = fill_gaps(counts)
    if any(count > 1 for count in filled):
        return None
    shown = [index for index, count in enumerate(filled) if count == 1]
    if not shown:
        return []
    first, last = shown[0], shown[-1]
    if last - first + 1 != len(shown):
        return None
    events: list[Event] = []
    if first > 0:
        events.append(Event("person_arrives", times[first], times[first], actor="person", zone=zone))
    if last < len(filled) - 1:
        events.append(Event("person_leaves", times[last], times[last], actor="person", zone=zone))
    return events


def relabel_people(clip: Clip, counts: Sequence[int], boxes: Sequence[list[dict]]) -> Clip | None:
    """The clip with its person events and person boxes taken from the detector; None when too crowded.

    Its other events (packages) stay as annotated; a clip left with no event at all is dropped, since its window
    was chosen around an activity the detector then did not see.
    """
    frames = sorted(clip.frames, key=lambda frame: frame.time)
    events = person_events([frame.time for frame in frames], counts)
    if events is None:
        return None
    kept = [event for event in clip.events if event.type not in PERSON_EVENTS]
    merged = sorted(kept + events, key=lambda event: (event.start, event.type))
    if not merged:
        return None
    relabeled = [
        replace(frame, objects=[o for o in frame.objects if o.get("label") != "person"] + list(found))
        for frame, found in zip(frames, boxes, strict=True)
    ]
    return replace(clip, frames=relabeled, events=merged, meta={**clip.meta, "person_events": "detector"})


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def merge_detections(found: Sequence[dict]) -> list[dict]:
    """Detections from the frame and its tiles with each person kept once: the highest score wins, and a box
    that overlaps a kept one by `SAME_PERSON_IOU` or lies mostly inside it is the same person."""
    kept: list[dict] = []
    for candidate in sorted(found, key=lambda d: -d["score"]):
        box = candidate["box"]
        area = max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))
        inside = [
            max(0.0, min(box[2], k["box"][2]) - max(box[0], k["box"][0]))
            * max(0.0, min(box[3], k["box"][3]) - max(box[1], k["box"][1]))
            / area
            for k in kept
        ]
        if all(_iou(box, k["box"]) < SAME_PERSON_IOU for k in kept) and all(share < 0.7 for share in inside):
            kept.append(candidate)
    return kept


def tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The whole frame, then four overlapping corner tiles that let a distant person fill more of the input."""
    tw, th = round(width * TILE_SHARE), round(height * TILE_SHARE)
    corners = [(0, 0), (width - tw, 0), (0, height - th), (width - tw, height - th)]
    return [(0, 0, width, height), *[(x, y, x + tw, y + th) for x, y in corners]]


class PersonDetector:
    """RT-DETR person boxes for a batch of keyframes, on `device` ("cuda" on Modal, "cpu" for a few samples)."""

    def __init__(self, device: str = "cuda") -> None:
        import torch  # noqa: PLC0415 - heavy, only where frames are detected
        from transformers import AutoImageProcessor, AutoModelForObjectDetection  # noqa: PLC0415

        self.torch, self.device = torch, device
        self.processor = AutoImageProcessor.from_pretrained(DETECTOR)
        self.model = AutoModelForObjectDetection.from_pretrained(DETECTOR).to(device).eval()

    def people(self, images: Sequence[Image.Image]) -> list[list[dict]]:
        """Per image, the people taller than `MIN_PERSON_HEIGHT` of it, as 0-1000 boxes with their scores,
        detected on the whole frame and on its tiles and merged."""
        crops, owners = [], []
        for index, image in enumerate(images):
            for window in tiles(image.width, image.height):
                crops.append((image.crop(window), window))
                owners.append(index)
        inputs = self.processor(images=[crop for crop, _ in crops], return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        sizes = self.torch.tensor([[crop.height, crop.width] for crop, _ in crops], device=self.device)
        results = self.processor.post_process_object_detection(outputs, threshold=PERSON_SCORE, target_sizes=sizes)
        found: list[list[dict]] = [[] for _ in images]
        for (_, (left, top, _, _)), owner, result in zip(crops, owners, results, strict=True):
            image = images[owner]
            for score, label, box in zip(result["scores"], result["labels"], result["boxes"], strict=True):
                x0, y0, x1, y1 = (float(v) for v in box)
                x0, x1, y0, y1 = x0 + left, x1 + left, y0 + top, y1 + top
                if self.model.config.id2label[int(label)] != "person" or (y1 - y0) / image.height < MIN_PERSON_HEIGHT:
                    continue
                w, h = image.width, image.height
                box_norm = [round(1000 * x0 / w), round(1000 * y0 / h), round(1000 * x1 / w), round(1000 * y1 / h)]
                found[owner].append({"label": "person", "box": box_norm, "score": round(float(score), 3)})
        return [merge_detections(people) for people in found]

    def relabel(self, clip: Clip, images: Sequence[Image.Image]) -> Clip | None:
        """`relabel_people` with this detector's counts; `images` are the clip's frames in time order."""
        found = self.people(images)
        relabeled = relabel_people(clip, [len(people) for people in found], found)
        if relabeled is None:
            return None
        return replace(relabeled, meta={**relabeled.meta, "people_per_frame": [len(people) for people in found]})
