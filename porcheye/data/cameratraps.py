"""Caltech Camera Traps (LILA, CDLA-Permissive) as PorchEye clips: animal bursts and empty triggers.

    python -m porcheye.data.cameratraps --metadata caltech_camera_traps.json.zip --splits CaltechCameraTrapsSplits_v0.json --out cct_plans.jsonl

Writes clip plans whose frames are LILA image URLs; `collect.py` downloads and resizes them on Modal.
A clip strings together the bursts of one camera within half an hour of one night or day. CCT's own
val locations become our test split, so no camera appears in two splits.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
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
IMAGE_BASE = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images"
SKIPPED = {"car", "insect", "bat", "pig", "cow"}  # not what a home camera reports, or too rare to learn
SPECIES = {"mountain_lion": "mountain lion"}
WINDOW_S = 1800
MAX_FRAMES = 16


@dataclass(frozen=True)
class Burst:
    location: str
    seq_id: str
    day: str
    frames: tuple[tuple[str, float], ...]
    species: tuple[str, ...]


def _load_json(path: Path) -> dict:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            return json.load(archive.open(archive.namelist()[0]))
    return json.loads(path.read_text())


def load_bursts(metadata: Path) -> list[Burst]:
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
        stamps = []
        for image, when in zip(images, whens, strict=True):
            seconds = when.hour * 3600 + when.minute * 60 + when.second
            if stamps and seconds <= stamps[-1][1]:
                seconds = stamps[-1][1] + 1  # burst frames often share a second
            stamps.append((image["file_name"], float(seconds)))
        day = images[0]["date_captured"][:10]
        bursts.append(
            Burst(
                str(images[0]["location"]), seq_id, day, tuple(stamps), tuple(sorted(SPECIES.get(s, s) for s in seen))
            )
        )
    return bursts


def location_split(location: str, test_locations: set[str]) -> str:
    if location in test_locations:
        return "test"
    return "val" if zlib.crc32(location.encode()) % 10 == 0 else "train"


def build_clips(bursts: list[Burst], test_locations: set[str], seed: int, empty_share: float = 0.2) -> list[Clip]:
    """Clips of consecutive bursts from one camera and day, at most `MAX_FRAMES` frames over `WINDOW_S` seconds."""
    rng = random.Random(seed)
    by_camera: dict[tuple[str, str], list[Burst]] = defaultdict(list)
    for burst in bursts:
        by_camera[(burst.location, burst.day)].append(burst)
    clips, empty = [], []
    for (location, day), group in sorted(by_camera.items()):
        group.sort(key=lambda burst: burst.frames[0][1])
        index = 0
        while index < len(group):
            chosen, frames = [], 0
            start = group[index].frames[0][1]
            while (
                index < len(group)
                and group[index].frames[-1][1] - start <= WINDOW_S
                and frames + len(group[index].frames) <= MAX_FRAMES
            ):
                chosen.append(group[index])
                frames += len(group[index].frames)
                index += 1
            if not chosen:
                index += 1
                continue
            events = [
                Event(
                    "animal_passes",
                    burst.frames[0][1],
                    burst.frames[-1][1],
                    actor="animal",
                    zone="yard",
                    species=" and ".join(burst.species),
                )
                for burst in chosen
                if burst.species
            ]
            clip_frames = [Frame(time, f"{IMAGE_BASE}/{name}") for burst in chosen for name, time in burst.frames]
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-clips", type=int, help="keep a seeded sample of this many clips per split share")
    args = parser.parse_args(argv)
    test_locations = set(_load_json(args.splits)["splits"]["val"])
    clips = build_clips(load_bursts(args.metadata), test_locations, args.seed)
    if args.max_clips and len(clips) > args.max_clips:
        clips = sorted(random.Random(args.seed).sample(clips, args.max_clips), key=lambda clip: clip.id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for clip in clips:
            handle.write(json.dumps(clip.to_json()) + "\n")
    counts = defaultdict(int)
    for clip in clips:
        counts[clip.split] += 1
    sys.stdout.write(
        json.dumps({"clips": len(clips), "by_split": dict(counts), "with_animals": sum(bool(c.events) for c in clips)})
        + "\n"
    )


if __name__ == "__main__":
    main()
