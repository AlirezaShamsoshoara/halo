import io
import json
import urllib.request

import pytest

from porcheye.data.meva import (
    ANNOTATION_ROOTS,
    find_next_page_url,
    list_activity_paths,
    parse_activities,
    parse_geom,
    parse_types,
    plan_paths,
    plan_video,
    unique_videos,
)

_ACTIVITIES = """
- {'meta': 'header'}
- {'act': {'act2': {'person_enters_scene_through_structure': 1.0}, 'actors': [{'id1': 6, 'timespan': [{'tsr0': [600, 660]}]}], 'id2': 5, 'timespan': [{'tsr0': [600, 660]}]}}
- {'act': {'act2': {'person_talks_to_person': 1.0}, 'actors': [{'id1': 9, 'timespan': [{'tsr0': [7000, 7600]}]}], 'id2': 9, 'timespan': [{'tsr0': [7000, 7600]}]}}
"""
_GEOM = "\n".join(
    f"- {{'geom': {{'g0': '{100 + f} 200 {300 + f} 700', 'id0': {f}, 'id1': 6, 'keyframe': True, 'ts0': {f}}}}}"
    for f in range(600, 661)
)
_TYPES = "- {'types': {'cset3': {'person': 1.0}, 'id1': 6}}\n- {'types': {'cset3': {'person': 1.0}, 'id1': 9}}"
_NAME = "2018-03-07.10-55-01.11-00-00.school.G423"


def test_parsers_read_activities_tracks_and_types():
    activities = parse_activities(_ACTIVITIES)
    assert [(a.name, a.start, a.end, a.actors) for a in activities][0] == (
        "person_enters_scene_through_structure",
        20.0,
        22.0,
        (6,),
    )
    tracks = parse_geom(_GEOM)
    assert set(tracks) == {6} and tracks[6][600] == (700, 200, 900, 700) and len(tracks[6]) == 61
    assert parse_types(_TYPES) == {6: "person", 9: "person"}


def test_plan_video_times_the_arrival_from_the_track_and_skips_other_activities():
    clips = plan_video(_NAME, "11", parse_activities(_ACTIVITIES), parse_geom(_GEOM), parse_types(_TYPES), seed=0)
    assert len(clips) == 1
    clip = clips[0]
    clock0 = 10 * 3600 + 55 * 60 + 1
    [event] = clip.events
    assert event.type == "person_arrives" and 20.0 <= event.start - clock0 <= 22.0
    shown = [f for f in clip.frames if f.objects]
    assert (
        shown
        and event.start == shown[0].time
        and all(o["label"] == "person" and "box_px" in o for f in shown for o in f.objects)
    )
    times = [f.time for f in clip.frames]
    assert all(b - a >= 1.0 for a, b in zip(times, times[1:], strict=False))
    assert clip.frames[0].image.startswith("https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/11/")


def test_plan_video_rejects_unknown_names():
    with pytest.raises(ValueError):
        plan_video("not-a-meva-name", "11", [], {}, {}, seed=0)


def test_find_next_page_url_reads_the_link_header():
    header = '<https://h/tree?page_token=abc>; rel="next", <https://h/tree?page=1>; rel="first"'
    assert find_next_page_url(header) == "https://h/tree?page_token=abc"
    assert find_next_page_url('<https://h/tree?page=1>; rel="first"') is None
    assert find_next_page_url(None) is None


class _Response(io.BytesIO):
    def __init__(self, entries, link):
        super().__init__(json.dumps(entries).encode())
        self.headers = {"Link": link} if link else {}


def test_list_activity_paths_follows_pages_and_keeps_activity_files(monkeypatch):
    pages = {
        "first": (
            [{"type": "tree", "path": "a/11"}, {"type": "blob", "path": f"a/11/{_NAME}.activities.yml"}],
            '<next-url>; rel="next"',
        ),
        "next-url": (
            [{"type": "blob", "path": f"a/11/{_NAME}.geom.yml"}, {"type": "blob", "path": "a/12/x.activities.yml"}],
            None,
        ),
    }
    seen = []

    def fake_urlopen(url, timeout):
        seen.append(url)
        return _Response(*pages["next-url" if url == "next-url" else "first"])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert list_activity_paths(roots=("a",)) == [f"a/11/{_NAME}.activities.yml", "a/12/x.activities.yml"]
    assert "recursive=true" in seen[0] and seen[1] == "next-url"


def test_unique_videos_prefers_the_first_root():
    first, second = ANNOTATION_ROOTS
    paths = [
        f"{second}/d/11/{_NAME}.activities.yml",
        f"{first}/d/11/{_NAME}.activities.yml",
        f"{second}/d/12/other.activities.yml",
    ]
    assert unique_videos(paths) == sorted(
        [f"{first}/d/11/{_NAME}.activities.yml", f"{second}/d/12/other.activities.yml"]
    )


def test_plan_paths_reads_the_three_files_and_skips_names_that_are_not_meva_clips():
    stem = f"kitware/2018-03-07/11/{_NAME}"
    texts = {
        f"{stem}.activities.yml": _ACTIVITIES,
        f"{stem}.geom.yml": _GEOM,
        f"{stem}.types.yml": _TYPES,
        "kitware/README.activities.yml": "[]",
    }
    clips = plan_paths([f"{stem}.activities.yml", "kitware/README.activities.yml"], texts.__getitem__, seed=0)
    assert len(clips) == 1 and clips[0].camera == "meva-G423"
