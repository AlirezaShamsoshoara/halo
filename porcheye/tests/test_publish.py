from porcheye.data.publish import capped
from porcheye.schema import Clip, Event, Frame


def _clips(busy, empty):
    events = [Event("animal_passes", 1, 2)]
    return [Clip(f"b{i}", "cct", "c", "test", [Frame(1, "f.jpg")], events) for i in range(busy)] + [
        Clip(f"e{i}", "cct", "c", "test", [Frame(1, "f.jpg")], []) for i in range(empty)
    ]


def test_capped_keeps_the_share_of_empty_clips_and_is_seeded():
    clips = _clips(80, 20)
    picked = capped(clips, 10, seed=0)
    assert len(picked) == 10 and sum(not c.events for c in picked) == 2
    assert [c.id for c in picked] == [c.id for c in capped(clips, 10, seed=0)]
    assert capped(clips, 0, seed=0) == clips and capped(clips, 500, seed=0) == clips
