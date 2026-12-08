"""Caltech Camera Traps (LILA, CDLA-Permissive) as PorchEye clips: animal bursts and empty triggers.

Builds clip plans whose frames are LILA image URLs, on Modal: `modal run porcheye/data/collect.py::plan --source cct`,
then `::collect` downloads and resizes them.
A clip strings together the bursts of one camera within half an hour of one night or day, and bursts of one
species under `MERGE_GAP_S` apart are one visit. CCT's own val locations become our test split, so no camera
appears in two splits. The box file labels about a quarter of the images; an animal clip needs boxes so that
too-small animals are dropped and demonstrations know where to zoom.
"""

from __future__ import annotations

import json
import random
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from porcheye.questions import sample_questions
from porcheye.schema import Clip, Event, Frame

METADATA_URL = (
    "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip"
)
SPLITS_URL = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/CaltechCameraTrapsSplits_v0.json"
BOXES_URL = (
    "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_bboxes_20200316.json"
)
IMAGE_BASE = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images"
SKIPPED = {"car", "insect", "bat", "pig", "cow"}  # not what a home camera reports, or too rare to learn
SPECIES = {"mountain_lion": "mountain lion"}
WINDOW_S = 1800
MAX_FRAMES = 16
MERGE_GAP_S = 30.0
MIN_ANIMAL_AREA = 0.002  # an animal whose largest box is under this share of the frame cannot be told apart


@dataclass(frozen=True)
class Burst:
    location: str
    seq_id: str
    day: str
    frames: tuple[Frame, ...]
    species: tuple[str, ...]

    @property
    def largest_box_area(self) -> float | None:
        areas = [
            (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]) / 1e6 for f in self.frames for o in f.objects
        ]
        return max(areas) if areas else None


def _load_json(path: Path) -> dict:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            return json.load(archive.open(archive.namelist()[0]))
    return json.loads(path.read_text())


def load_boxes(path: Path) -> dict[str, list[dict]]:
    """Each boxed image's objects, keyed by file name, as `{"label", "box"}` in 0-1000 coordinates."""
    data = _load_json(path)
    names = {category["id"]: SPECIES.get(category["name"], category["name"]) for category in data["categories"]}
    sizes = {image["id"]: (image["file_name"], image["width"], image["height"]) for image in data["images"]}
    boxes: dict[str, list[dict]] = defaultdict(list)
    for annotation in data["annotations"]:
        if not annotation.get("bbox") or annotation["image_id"] not in sizes:
            continue
        name, width, height = sizes[annotation["image_id"]]
        x, y, w, h = annotation["bbox"]
        box = [
            round(1000 * x / width),
            round(1000 * y / height),
            round(1000 * (x + w) / width),
            round(1000 * (y + h) / height),
        ]
        boxes[name].append({"label": names[annotation["category_id"]], "box": box})
    return dict(boxes)


def load_bursts(metadata: Path, boxes: dict[str, list[dict]] | None = None) -> list[Burst]:
    """One burst per camera-trap sequence, labeled with the species seen in any of its frames."""
    data = _load_json(metadata)
    names = {category["id"]: category["name"] for category in data["categories"]}
    labels: dict[str, set[str]] = defaultdict(set)
    for annotation in data["annotations"]:
        labels[annotation["image_id"]].add(names[annotation["category_id"]])
    sequences: dict[str, list[dict]] = defaultdict(list)
    for image in data["images"]:
        if image.get("date_captured") and image.get("location") is not None:
            sequences[image["seq_id"]].append(image)
    bursts = []
    for seq_id, images in sequences.items():
        images.sort(key=lambda image: image.get("frame_num", 0))
        seen = set().union(*(labels[image["id"]] for image in images)) - {"empty"}
        if seen & SKIPPED or len({image["location"] for image in images}) != 1:
            continue
        try:
            whens = [datetime.strptime(image["date_captured"], "%Y-%m-%d %H:%M:%S") for image in images]
        except ValueError:
            continue  # a few sequences carry malformed capture times
        frames: list[Frame] = []
        for image, when in zip(images, whens, strict=True):
            seconds = float(when.hour * 3600 + when.minute * 60 + when.second)
            if frames and seconds <= frames[-1].time:
                seconds = frames[-1].time + 1  # burst frames often share a second
            frames.append(Frame(seconds, image["file_name"], list((boxes or {}).get(image["file_name"], []))))
        day = images[0]["date_captured"][:10]
        species = tuple(sorted(SPECIES.get(s, s) for s in seen))
        bursts.append(Burst(str(images[0]["location"]), seq_id, day, tuple(frames), species))
    return bursts


def visits(bursts: list[Burst]) -> list[Event]:
    """One `animal_passes` per visit: consecutive bursts of one species under `MERGE_GAP_S` apart merge."""
    events: list[Event] = []
    for burst in sorted((b for b in bursts if b.species), key=lambda b: b.frames[0].time):
        species = " and ".join(burst.species)
        first, last = burst.frames[0].time, burst.frames[-1].time
        previous = events[-1] if events else None
        if previous and previous.species == species and first - previous.end <= MERGE_GAP_S:
            events[-1] = Event("animal_passes", previous.start, last, actor="animal", zone="yard", species=species)
        else:
            events.append(Event("animal_passes", first, last, actor="animal", zone="yard", species=species))
    return events


def location_split(location: str, test_locations: set[str]) -> str:
    if location in test_locations:
        return "test"
    return "val" if zlib.crc32(location.encode()) % 10 == 0 else "train"


def build_clips(
    bursts: list[Burst], test_locations: set[str], seed: int, empty_share: float = 0.2, require_boxes: bool = True
) -> list[Clip]:
    """Clips of consecutive bursts from one camera and day, at most `MAX_FRAMES` frames over `WINDOW_S` seconds.

    With `require_boxes`, a clip with an animal burst that has no box, or whose animal stays under
    `MIN_ANIMAL_AREA` of the frame, is left out.
    """
    rng = random.Random(seed)
    by_camera: dict[tuple[str, str], list[Burst]] = defaultdict(list)
    for burst in bursts:
        by_camera[(burst.location, burst.day)].append(burst)
    clips, empty = [], []
    for (location, day), group in sorted(by_camera.items()):
        group.sort(key=lambda burst: burst.frames[0].time)
        index = 0
        while index < len(group):
            chosen, frames = [], 0
            start = group[index].frames[0].time
            while (
                index < len(group)
                and group[index].frames[-1].time - start <= WINDOW_S
                and frames + len(group[index].frames) <= MAX_FRAMES
            ):
                chosen.append(group[index])
                frames += len(group[index].frames)
                index += 1
            if not chosen:
                index += 1
                continue
            animals = [burst for burst in chosen if burst.species]
            areas = [burst.largest_box_area for burst in animals]
            if require_boxes and any(area is None or area < MIN_ANIMAL_AREA for area in areas):
                continue
            events = visits(animals)
            clip_frames = [
                Frame(frame.time, f"{IMAGE_BASE}/{frame.image}", frame.objects)
                for burst in chosen
                for frame in burst.frames
            ]
            if len(clip_frames) < 4:
                continue
            first, last = clip_frames[0].time, clip_frames[-1].time
            clip = Clip(
                id=f"cct-{location}-{day}-{chosen[0].seq_id[:8]}",
                source="cct",
                camera=f"cct-{location}",
                split=location_split(location, test_locations),
                frames=clip_frames,
                events=events,
                questions=sample_questions(events, first, last, rng, count=2),
                meta={"day": day, "bursts": [burst.seq_id for burst in chosen]},
            )
            (clips if events else empty).append(clip)
    rng.shuffle(empty)
    keep_empty = int(len(clips) * empty_share / (1 - empty_share))
    return sorted(clips + empty[:keep_empty], key=lambda clip: clip.id)


def build_plans(metadata: Path, splits: Path, boxes: Path | None, seed: int) -> list[Clip]:
    """Clips from LILA's metadata, split and box files; CCT's own val locations become our test split.

    Without a box file, animal clips are kept unfiltered and carry no boxes.
    """
    box_map = load_boxes(boxes) if boxes else None
    test_locations = set(_load_json(splits)["splits"]["val"])
    return build_clips(load_bursts(metadata, box_map), test_locations, seed, require_boxes=box_map is not None)
