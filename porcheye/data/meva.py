"""MEVA (CC BY 4.0) door and object activities as PorchEye clips.

    python -m porcheye.data.meva --activities-dir .cache/meva/activities --out meva_plans.jsonl

MEVA's activity labels map onto ours only in part, so this keeps short windows whose annotated
activities are all ones that map, and whose mapped events every keyframe set can see. The rest of MEVA
(people talking, phones, vehicles turning) is left out rather than mislabeled. Frames are extracted on
Modal by `collect.py`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from porcheye.keyframes import select_anchor_times
from porcheye.questions import sample_questions
from porcheye.schema import Clip, Event, Frame

VIDEO_BASE = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"
FPS = 30.0
# MEVA activity -> (our event, the moment our timing rules use: activity start or end)
MAPPED = {
    "person_enters_scene_through_structure": ("person_arrives", "start"),
    "person_exits_scene_through_structure": ("person_leaves", "end"),
    "person_puts_down_object": ("package_delivered", "end"),
    "person_picks_up_object": ("package_picked_up", "start"),
}
_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.(\d{2})-(\d{2})-(\d{2})\.(\d{2}-\d{2}-\d{2})\.([a-z]+)\.(G\d+)$")


@dataclass(frozen=True)
class Activity:
    name: str
    start: float
    end: float


def parse_activities(text: str) -> list[Activity]:
    """Activities of one KPF `activities.yml`, times in seconds from the start of the video."""
    out = []
    for item in yaml.safe_load(text) or []:
        act = item.get("act") if isinstance(item, dict) else None
        if not act:
            continue
        name = next(iter(act["act2"]))
        first, last = act["timespan"][0]["tsr0"]
        out.append(Activity(name, first / FPS, last / FPS))
    return out


def camera_split(camera: str) -> str:
    bucket = zlib.crc32(camera.encode()) % 10
    return "test" if bucket < 2 else "val" if bucket == 2 else "train"


def plan_video(
    basename: str, folder: str, activities: list[Activity], seed: int, window: tuple[float, float] = (60.0, 120.0)
) -> list[Clip]:
    """Windows of one 5-minute video whose activities are all mapped, with 1 to 4 events."""
    match = _NAME.match(basename)
    if not match:
        raise ValueError(f"unexpected MEVA clip name {basename!r}")
    date, hh, mm, ss, _, location, camera = match.groups()
    clock0 = int(hh) * 3600 + int(mm) * 60 + int(ss)
    rng = random.Random(f"meva:{seed}:{basename}")
    video_end = max((a.end for a in activities), default=0.0)
    clips = []
    start = rng.uniform(0, 20)
    while start + window[0] <= max(video_end, 300.0):
        length = rng.uniform(*window)
        end = start + length
        inside = [a for a in activities if a.end >= start and a.start <= end]
        if inside and all(a.name in MAPPED and start <= a.start and a.end <= end for a in inside) and len(inside) <= 4:
            moments = [(a, a.start if MAPPED[a.name][1] == "start" else a.end) for a in inside]
            count = rng.choice((8, 12, 16))
            offsets = select_anchor_times(start, end, [start, end, *(t for _, t in moments)], count, min_gap=0.5)
            events = []
            for activity, moment in moments:
                kind = MAPPED[activity.name][0]
                nearest = min(offsets, key=lambda t: abs(t - moment))
                if abs(nearest - moment) > 0.5:
                    events = None
                    break
                zone = "front_door" if kind.startswith("person") else "porch"
                obj = "bag" if kind.startswith("package") else None
                events.append(Event(kind, clock0 + nearest, clock0 + nearest, actor="person", object=obj, zone=zone))
            if events:
                frames = [
                    Frame(clock0 + t, f"{VIDEO_BASE}/{date}/{folder}/{basename}.r13.avi#t={t:.3f}") for t in offsets
                ]
                clip = Clip(
                    f"meva-{camera}-{date}-{hh}{mm}{ss}-{int(start):03d}",
                    "meva",
                    f"meva-{camera}",
                    camera_split(camera),
                    frames,
                    events,
                    sample_questions(events, frames[0].time, frames[-1].time, rng, count=2),
                    {"location": location, "video": basename, "window_s": [start, end]},
                )
                clips.append(clip)
        start = end
    return clips


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--activities-dir",
        type=Path,
        required=True,
        help="folder of *.activities.yml plus act_paths.txt (their repo paths)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    folders = {
        Path(line).name: Path(line).parent.name for line in (args.activities_dir / "act_paths.txt").read_text().split()
    }
    clips = []
    for path in sorted(args.activities_dir.glob("*.activities.yml")):
        basename = path.name.removesuffix(".activities.yml")
        clips.extend(plan_video(basename, folders[path.name], parse_activities(path.read_text()), args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(clip.to_json()) + "\n" for clip in clips))
    by_split: dict[str, int] = {}
    for clip in clips:
        by_split[clip.split] = by_split.get(clip.split, 0) + 1
    sys.stdout.write(
        json.dumps({"clips": len(clips), "by_split": by_split, "events": sum(len(clip.events) for clip in clips)})
        + "\n"
    )


if __name__ == "__main__":
    main()
