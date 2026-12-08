from porcheye.data.people import merge_detections, person_events, relabel_people, tiles
from porcheye.schema import Clip, Event, Frame


def test_person_events_follow_the_timing_rules():
    times = [0, 10, 20, 30, 40]
    assert [(e.type, e.start) for e in person_events(times, [0, 1, 1, 0, 0])] == [
        ("person_arrives", 10),
        ("person_leaves", 20),
    ]
    assert [(e.type, e.start) for e in person_events(times, [1, 1, 0, 0, 0])] == [("person_leaves", 10)]
    assert [(e.type, e.start) for e in person_events(times, [0, 0, 0, 1, 1])] == [("person_arrives", 30)]
    assert person_events(times, [1, 1, 1, 1, 1]) == [] and person_events(times, [0, 0, 0, 0, 0]) == []
    assert person_events(times, [0, 2, 1, 0, 0]) is None


def test_a_single_missed_keyframe_is_filled_and_a_second_visit_is_refused():
    times = [0, 10, 20, 30, 40, 50]
    assert [(e.type, e.start) for e in person_events(times, [0, 1, 0, 1, 1, 0])] == [
        ("person_arrives", 10),
        ("person_leaves", 40),
    ]
    assert person_events(times, [0, 1, 0, 0, 1, 0]) is None


def test_relabel_keeps_package_events_and_replaces_person_ones():
    frames = [
        Frame(
            float(t), f"{t}.jpg", [{"label": "person", "box": [0, 0, 10, 10]}, {"label": "bag", "box": [1, 1, 2, 2]}]
        )
        for t in (0, 10, 20)
    ]
    clip = Clip(
        "m",
        "meva",
        "cam",
        "train",
        frames,
        [Event("person_arrives", 0, 0), Event("package_delivered", 10, 10, object="bag")],
    )
    out = relabel_people(clip, [0, 1, 0], [[], [{"label": "person", "box": [5, 5, 50, 50]}], []])
    assert [(e.type, e.start) for e in out.events] == [
        ("package_delivered", 10),
        ("person_arrives", 10),
        ("person_leaves", 10),
    ]
    assert out.frames[1].objects == [{"label": "bag", "box": [1, 1, 2, 2]}, {"label": "person", "box": [5, 5, 50, 50]}]
    assert relabel_people(clip, [2, 0, 0], [[], [], []]) is None
    empty = Clip("e", "meva", "cam", "train", frames, [Event("person_arrives", 0, 0)])
    assert relabel_people(empty, [0, 0, 0], [[], [], []]) is None


def test_tiles_cover_the_frame_and_merging_keeps_each_person_once():
    windows = tiles(1000, 500)
    assert windows[0] == (0, 0, 1000, 500) and len(windows) == 5
    assert {(w[0], w[1]) for w in windows[1:]} == {(0, 0), (400, 0), (0, 200), (400, 200)}
    whole = {"label": "person", "box": [100, 100, 200, 400], "score": 0.9}
    same_from_tile = {"label": "person", "box": [105, 110, 198, 390], "score": 0.7}
    part_of_it = {"label": "person", "box": [110, 100, 190, 200], "score": 0.5}
    other = {"label": "person", "box": [600, 100, 650, 300], "score": 0.45}
    assert merge_detections([same_from_tile, other, whole, part_of_it]) == [whole, other]
