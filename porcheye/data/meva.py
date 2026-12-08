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
ANNOTATION_ROOTS = ("annotation/DIVA-phase-2/MEVA/kitware", "annotation/DIVA-phase-2/MEVA/kitware-meva-training")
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
    actors: tuple[int, ...] = ()


_G0 = re.compile(r"'g0': '(\d+) (\d+) (\d+) (\d+)'")
_ID1 = re.compile(r"'id1': (\d+)")
_TS0 = re.compile(r"'ts0': (\d+)")
_TYPE = re.compile(r"'cset3': \{'([a-z_]+)'")


def parse_activities(text: str) -> list[Activity]:
    """Activities of one KPF `activities.yml`, times in seconds from the start of the video."""
    out = []
    for item in yaml.safe_load(text) or []:
        act = item.get("act") if isinstance(item, dict) else None
        if not act:
            continue
        name = next(iter(act["act2"]))
        first, last = act["timespan"][0]["tsr0"]
        actors = tuple(int(actor["id1"]) for actor in act.get("actors", []) if "id1" in actor)
        out.append(Activity(name, first / FPS, last / FPS, actors))
    return out


def parse_geom(text: str) -> dict[int, dict[int, tuple[int, int, int, int]]]:
    """Each actor's pixel box per video frame, from a KPF `geom.yml`, read line by line (the files are large)."""
    tracks: dict[int, dict[int, tuple[int, int, int, int]]] = {}
    for line in text.splitlines():
        box, actor, frame = _G0.search(line), _ID1.search(line), _TS0.search(line)
        if box and actor and frame:
            tracks.setdefault(int(actor.group(1)), {})[int(frame.group(1))] = tuple(int(v) for v in box.groups())
    return tracks


def parse_types(text: str) -> dict[int, str]:
    """Each actor's type (person, vehicle, object, ...) from a KPF `types.yml`."""
    types = {}
    for line in text.splitlines():
        kind, actor = _TYPE.search(line), _ID1.search(line)
        if kind and actor:
            types[int(actor.group(1))] = kind.group(1)
    return types


def camera_split(camera: str) -> str:
    bucket = zlib.crc32(camera.encode()) % 10
    return "test" if bucket < 2 else "val" if bucket == 2 else "train"


def _box_at(
    track: dict[int, tuple[int, int, int, int]], seconds: float, slack: int = 3
) -> tuple[int, int, int, int] | None:
    frame = round(seconds * FPS)
    for offset in range(slack + 1):
        for candidate in (frame - offset, frame + offset):
            if candidate in track:
                return track[candidate]
    return None


def _clusters(activities: list[Activity], gap_s: float, max_size: int) -> list[list[Activity]]:
    groups: list[list[Activity]] = []
    for activity in sorted(activities, key=lambda a: a.start):
        if groups and activity.start - max(a.end for a in groups[-1]) < gap_s and len(groups[-1]) < max_size:
            groups[-1].append(activity)
        else:
            groups.append([activity])
    return groups


def plan_video(
    basename: str,
    folder: str,
    activities: list[Activity],
    tracks: dict[int, dict[int, tuple[int, int, int, int]]],
    types: dict[int, str],
    seed: int,
) -> list[Clip]:
    """Short windows around clusters of mapped activities, timed from the actors' tracks.

    A window starts a few seconds before its first activity and ends a few after its last. It is skipped when
    another activity, or the track of an actor outside its activities, reaches into it, or when a track gives no
    keyframe that shows its event. MEVA tracks a person only during an activity, so these arrival and departure
    times are provisional: `people.py` recomputes them from a person detector once the frames exist.
    """
    match = _NAME.match(basename)
    if not match:
        raise ValueError(f"unexpected MEVA clip name {basename!r}")
    date, hh, mm, ss, _, location, camera = match.groups()
    clock0 = int(hh) * 3600 + int(mm) * 60 + int(ss)
    rng = random.Random(f"meva:{seed}:{basename}")
    spans = {actor: (min(track) / FPS, max(track) / FPS) for actor, track in tracks.items() if track}
    clips = []
    for group in _clusters([a for a in activities if a.name in MAPPED], gap_s=10.0, max_size=3):
        start = max(0.0, min(a.start for a in group) - rng.uniform(3.0, 10.0))
        end = max(a.end for a in group) + rng.uniform(3.0, 10.0)
        members = set(group)
        if any(a not in members and a.end >= start and a.start <= end for a in activities):
            continue
        actors = {actor for a in group for actor in a.actors}
        if any(actor not in actors and s0 <= end and s1 >= start for actor, (s0, s1) in spans.items()):
            continue
        anchors = [start, end]
        for activity in group:
            for actor in activity.actors:
                if actor in spans:
                    s0, s1 = spans[actor]
                    anchors += [max(s0, activity.start) + 0.2, min(s1, activity.end) - 0.2]
            anchors += [activity.start, activity.end]
        offsets = select_anchor_times(start, end, anchors, rng.choice((8, 12)), min_gap=1.0)
        events = []
        for activity in group:
            kind, rule = MAPPED[activity.name]
            people = [actor for actor in activity.actors if types.get(actor, "person") == "person" and actor in tracks]
            if kind in ("person_arrives", "person_leaves"):
                shown = [t for t in offsets if people and _box_at(tracks[people[0]], t) is not None]
                if not shown:
                    events = None
                    break
                moment = shown[0] if kind == "person_arrives" else shown[-1]
            else:
                target = activity.start if rule == "start" else activity.end
                moment = min(offsets, key=lambda t: abs(t - target))
                if abs(moment - target) > 1.0:
                    events = None
                    break
            obj = "bag" if kind.startswith("package") else None
            events.append(
                Event(kind, clock0 + moment, clock0 + moment, actor="person", object=obj)
            )  # campus scenes: no home zone fits
        if not events:
            continue
        frames = []
        for t in offsets:
            objects = []
            for actor in sorted(actors):
                box = _box_at(tracks.get(actor, {}), t)
                if box is not None:
                    objects.append(
                        {"label": "bag" if types.get(actor) not in (None, "person") else "person", "box_px": list(box)}
                    )
            frames.append(Frame(clock0 + t, f"{VIDEO_BASE}/{date}/{folder}/{basename}.r13.avi#t={t:.3f}", objects))
        clip = Clip(
            f"meva-{camera}-{date}-{hh}{mm}{ss}-{int(start):03d}",
            "meva",
            f"meva-{camera}",
            camera_split(camera),
            frames,
            sorted(events, key=lambda e: (e.start, e.type)),
            sample_questions(events, frames[0].time, frames[-1].time, rng, count=2),
            {"location": location, "video": basename, "window_s": [start, end]},
        )
        clips.append(clip)
    return clips


def find_next_page_url(link_header: str | None) -> str | None:
    """The `rel="next"` URL of an HTTP Link header, or None on the last page."""
    found = _NEXT_LINK.search(link_header or "")
    return found.group(1) if found else None


def list_activity_paths(roots: Sequence[str] = ANNOTATION_ROOTS, timeout_s: float = 60) -> list[str]:
    """Repository paths of every `*.activities.yml` under `roots`, read page by page from GitLab's tree API."""
    paths: list[str] = []
    for root in roots:
        query = {"path": root, "recursive": "true", "per_page": 100, "pagination": "keyset"}
        url: str | None = f"{TREE_API}?{urllib.parse.urlencode(query)}"
        while url:
            with urllib.request.urlopen(url, timeout=timeout_s) as response:
                entries = json.load(response)
                url = find_next_page_url(response.headers.get("Link"))
            paths.extend(e["path"] for e in entries if e["type"] == "blob" and e["path"].endswith(".activities.yml"))
    return sorted(paths)


def _root_rank(path: str) -> int:
    return next((i for i, root in enumerate(ANNOTATION_ROOTS) if path.startswith(root + "/")), len(ANNOTATION_ROOTS))


def unique_videos(paths: Sequence[str]) -> list[str]:
    """One `activities.yml` per video: the first root in `ANNOTATION_ROOTS` that annotates it wins."""
    best: dict[str, str] = {}
    for path in sorted(paths, key=_root_rank):
        best.setdefault(PurePosixPath(path).name, path)
    return sorted(best.values())


def plan_paths(paths: Sequence[str], read: Callable[[str], str], seed: int) -> list[Clip]:
    """Clips of every listed `activities.yml`, with its `geom.yml` and `types.yml` beside it; `read` returns a
    file's text from its repository path. A file whose name is not a MEVA clip name is skipped with a warning."""
    clips = []
    for path in paths:
        posix = PurePosixPath(path)
        basename = posix.name.removesuffix(".activities.yml")
        if not _NAME.match(basename):
            logger.warning("skipping %s: not a MEVA clip name", path)
            continue
        stem = str(posix.parent / basename)
        tracks = parse_geom(read(f"{stem}.geom.yml"))
        types = parse_types(read(f"{stem}.types.yml"))
        clips.extend(plan_video(basename, posix.parent.name, parse_activities(read(path)), tracks, types, seed))
    return clips
