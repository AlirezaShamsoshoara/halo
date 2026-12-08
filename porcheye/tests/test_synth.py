from collections import Counter

from porcheye.synth.scenarios import HELDOUT_TEMPLATES, edit_plan, make_plans, make_scene, scene_split
from porcheye.timeline import Presence, derive_events, frame_states


def _p(entity, kind, start, end, look="x", **kwargs):
    return Presence(entity, kind, start, end, ((start, look),), **kwargs)


def test_derive_events_follows_the_timing_rules():
    times = [0, 10, 20, 30, 40, 50]
    presences = [
        _p("courier", "person", 5, 25, actor="courier", zone="front_door"),
        _p("box", "package", 15, 99, actor="courier", object="box", zone="front_door"),
        _p("fox", "animal", 28, 45, species="fox", zone="yard"),
        _p("walker", "street", 0, 50),
        _p("blink", "person", 31, 33),
    ]
    events = [(e.type, e.start, e.end) for e in derive_events(presences, times)]
    assert events == [
        ("person_arrives", 10, 10),
        ("package_delivered", 20, 20),
        ("person_leaves", 20, 20),
        ("animal_passes", 30, 40),
    ]


def test_things_already_there_did_not_arrive_and_pickups_time_to_the_gone_frame():
    times = [0, 10, 20, 30]
    presences = [
        _p("box", "package", -5, 12, object="box", zone="front_door", taken_by="resident"),
        _p("resident", "person", 8, 40, actor="resident"),
        _p("car", "vehicle", -5, 99, zone="driveway"),
    ]
    events = [(e.type, e.start, e.actor) for e in derive_events(presences, times)]
    assert events == [("person_arrives", 10, "resident"), ("package_picked_up", 20, "resident")]


def test_mail_carrier_visits_also_deliver_mail():
    events = derive_events([_p("m", "person", 5, 15, actor="mail_carrier", zone="mailbox")], [0, 10, 20])
    assert [e.type for e in events] == ["mail_delivered", "person_arrives", "person_leaves"]


def test_frame_states_list_what_is_visible():
    presences = [
        Presence("c", "person", 0, 10, ((0, "walking up"), (5, "turning away"))),
        _p("b", "package", 5, 20, "box"),
    ]
    assert frame_states(presences, [1, 6, 15]) == [("walking up",), ("box", "turning away"), ("box",)]


def test_plans_are_deterministic_and_consistent():
    plans = make_plans(scenes=30, clips_per_scene=5, seed=7)
    assert [(p.id, p.events) for p in plans] == [
        (p.id, p.events) for p in make_plans(scenes=30, clips_per_scene=5, seed=7)
    ]
    for plan in plans:
        assert len(plan.times) == len(plan.states) and len(plan.times) in (8, 12, 16)
        assert plan.times == sorted(plan.times)
        assert all(event.start in plan.times and event.end in plan.times for event in plan.events)
        assert plan.split == scene_split(plan.scene.id)
        if plan.template in HELDOUT_TEMPLATES:
            assert plan.split == "test"
    templates = Counter(plan.template for plan in plans)
    assert templates["quiet"] > 0 and templates["delivery_drop"] > 0
    assert any(not plan.events for plan in plans) and any(plan.events for plan in plans)


def test_scene_splits_cover_all_three():
    assert {make_scene(index, 0).split for index in range(60)} == {"train", "val", "test"}


def test_edit_plan_builds_each_state_on_a_contained_one():
    states = [(), ("box",), ("box", "courier"), ("courier walking",), ("box", "courier"), ("box", "box 2", "courier")]
    steps = edit_plan(states)
    assert [step.state for step in steps] == [
        ("box",),
        ("courier walking",),
        ("box", "courier"),
        ("box", "box 2", "courier"),
    ]
    by_state = {step.state: step for step in steps}
    assert by_state[("box", "courier")].parent == ("box",)
    assert by_state[("box", "box 2", "courier")].parent == ("box", "courier")
    assert "Add box 2." in by_state[("box", "box 2", "courier")].instruction
    assert by_state[("courier walking",)].parent == ()
