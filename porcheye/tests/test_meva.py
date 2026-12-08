import io
import json
import urllib.request

import pytest

from porcheye.data.meva import find_next_page_url, list_activity_paths, parse_activities, plan_paths, plan_video

_YAML = """
- {'meta': 'header'}
- {'act': {'act2': {'person_enters_scene_through_structure': 1.0}, 'actors': [{'id1': 6, 'timespan': [{'tsr0': [600, 660]}]}], 'id2': 5, 'timespan': [{'tsr0': [600, 660]}]}}
- {'act': {'act2': {'person_exits_scene_through_structure': 1.0}, 'actors': [{'id1': 8, 'timespan': [{'tsr0': [1500, 1560]}]}], 'id2': 7, 'timespan': [{'tsr0': [1500, 1560]}]}}
- {'act': {'act2': {'person_talks_to_person': 1.0}, 'actors': [{'id1': 9, 'timespan': [{'tsr0': [7000, 7600]}]}], 'id2': 9, 'timespan': [{'tsr0': [7000, 7600]}]}}
"""
_NAME = "2018-03-07.10-55-01.11-00-00.school.G423"


def test_parse_activities_converts_frames_to_seconds():
    activities = parse_activities(_YAML)
    assert [(a.name, a.start, a.end) for a in activities][:2] == [
        ("person_enters_scene_through_structure", 20.0, 22.0),
        ("person_exits_scene_through_structure", 50.0, 52.0),
    ]


def test_plan_video_keeps_only_windows_whose_activities_all_map():
    clips = plan_video(_NAME, "11", parse_activities(_YAML), seed=0, window=(60.0, 60.0))
    assert clips, "the first window holds only mapped door activities"
    for clip in clips:
        assert all(
            frame.image.startswith("https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/11/")
            for frame in clip.frames
        )
        times = [frame.time for frame in clip.frames]
        assert all(event.start in times for event in clip.events)
        assert clip.source == "meva" and clip.camera == "meva-G423"
    first = clips[0]
    clock0 = 10 * 3600 + 55 * 60 + 1
    assert [(e.type, e.start - clock0) for e in first.events] == [
        ("person_arrives", pytest.approx(20.0, abs=0.5)),
        ("person_leaves", pytest.approx(52.0, abs=0.5)),
    ]
    assert not any(clip.meta["window_s"][0] <= 240 <= clip.meta["window_s"][1] for clip in clips), (
        "the talking window is skipped"
    )


def test_plan_video_rejects_unknown_names():
    with pytest.raises(ValueError):
        plan_video("not-a-meva-name", "11", [], seed=0)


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
        key = "next-url" if url == "next-url" else "first"
        seen.append(url)
        return _Response(*pages[key])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert list_activity_paths() == ["a/11/" + _NAME + ".activities.yml", "a/12/x.activities.yml"]
    assert "recursive=true" in seen[0] and seen[1] == "next-url"


def test_plan_paths_reads_each_file_and_skips_names_that_are_not_meva_clips():
    texts = {f"kitware/2018-03-07/11/{_NAME}.activities.yml": _YAML, "kitware/README.activities.yml": "[]"}
    clips = plan_paths(sorted(texts), texts.__getitem__, seed=0)
    assert clips and all(clip.camera == "meva-G423" for clip in clips)
    assert (
        clips[0].frames[0].image.startswith("https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/11/")
    )
