"""MEVA (CC BY 4.0) door and object activities as PorchEye clips.

Plans are built on Modal from Kitware's annotations on GitLab: `modal run porcheye/data/collect.py::plan --source meva`.
MEVA's activity labels map onto ours only in part, so this keeps short windows whose annotated
activities are all ones that map, and whose mapped events every keyframe set can see. The rest of MEVA
(people talking, phones, vehicles turning) is left out rather than mislabeled. `collect.py` extracts the
frames on Modal.
"""

from __future__ import annotations

import json
import logging
import random
import re
import urllib.parse
import urllib.request
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

import yaml

from porcheye.keyframes import select_anchor_times
from porcheye.questions import sample_questions
from porcheye.schema import Clip, Event, Frame

logger = logging.getLogger(__name__)

VIDEO_BASE = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"
TREE_API = "https://gitlab.kitware.com/api/v4/projects/meva%2Fmeva-data-repo/repository/tree"
RAW_BASE = "https://gitlab.kitware.com/meva/meva-data-repo/-/raw/master"
ANNOTATION_ROOT = "annotation/DIVA-phase-2/MEVA/kitware"
FPS = 30.0
# MEVA activity -> (our event, the moment our timing rules use: activity start or end)
MAPPED = {
    "person_enters_scene_through_structure": ("person_arrives", "start"),
    "person_exits_scene_through_structure": ("person_leaves", "end"),
    "person_puts_down_object": ("package_delivered", "end"),
    "person_picks_up_object": ("package_picked_up", "start"),
}
_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.(\d{2})-(\d{2})-(\d{2})\.(\d{2}-\d{2}-\d{2})\.([a-z]+)\.(G\d+)$")
_NEXT_LINK = re.compile(r'<([^>]+)>;\s*rel="next"')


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


def find_next_page_url(link_header: str | None) -> str | None:
    """The `rel="next"` URL of an HTTP Link header, or None on the last page."""
    found = _NEXT_LINK.search(link_header or "")
    return found.group(1) if found else None


def list_activity_paths(timeout_s: float = 60) -> list[str]:
    """Repository paths of every Kitware `*.activities.yml`, read page by page from GitLab's tree API."""
    query = {"path": ANNOTATION_ROOT, "recursive": "true", "per_page": 100, "pagination": "keyset"}
    url: str | None = f"{TREE_API}?{urllib.parse.urlencode(query)}"
    paths: list[str] = []
    while url:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            entries = json.load(response)
            url = find_next_page_url(response.headers.get("Link"))
        paths.extend(e["path"] for e in entries if e["type"] == "blob" and e["path"].endswith(".activities.yml"))
    return sorted(paths)


def plan_paths(paths: Sequence[str], read: Callable[[str], str], seed: int) -> list[Clip]:
    """Clips of every listed `activities.yml`; `read` returns a file's text from its repository path.

    A file whose name is not a MEVA clip name is skipped with a warning.
    """
    clips = []
    for path in paths:
        posix = PurePosixPath(path)
        basename = posix.name.removesuffix(".activities.yml")
        if not _NAME.match(basename):
            logger.warning("skipping %s: not a MEVA clip name", path)
            continue
        clips.extend(plan_video(basename, posix.parent.name, parse_activities(read(path)), seed))
    return clips
