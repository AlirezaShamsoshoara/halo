import json

import pytest

from porcheye.schema import Clip, Event, Frame, Question, format_clock, parse_clock, parse_output, target_json


def test_clock_round_trip_and_wrap():
    assert format_clock(14 * 3600 + 2 * 60 + 13) == "14:02:13"
    assert parse_clock("14:02:13") == 50533
    assert format_clock(86_400 + 5) == "00:00:05"
    with pytest.raises(ValueError):
        parse_clock("25:00:00")
    with pytest.raises(ValueError):
        parse_clock("2pm")


def test_event_rejects_unknown_type_and_reversed_times():
    with pytest.raises(ValueError):
        Event("person_teleports", 0, 1)
    with pytest.raises(ValueError):
        Event("person_arrives", 10, 5)


def test_target_json_orders_events_and_drops_empty_fields():
    events = [
        Event("person_leaves", 200, 210, actor="courier"),
        Event("package_delivered", 100, 120, actor="courier", object="box"),
    ]
    payload = json.loads(target_json(events, "s", None))
    assert [event["type"] for event in payload["events"]] == ["package_delivered", "person_leaves"]
    assert "zone" not in payload["events"][0]
    assert payload["answer"] is None


def test_parse_output_reads_fenced_json_after_reasoning():
    reply = '<think>{"not": "this"}</think>Here you go:\n```json\n{"events": [{"type": "animal_passes", "start": "01:00:00", "end": "01:00:09", "species": "raccoon"}], "summary": "A raccoon.", "answer": null}\n```'
    parsed = parse_output(reply)
    assert parsed.valid
    assert parsed.events == [Event("animal_passes", 3600, 3609, species="raccoon")]


def test_parse_output_keeps_good_events_and_records_bad_ones():
    reply = json.dumps(
        {
            "events": [
                {"type": "package_delivered", "start": "10:00:00", "end": "10:00:05"},
                {"type": "alien", "start": "10:00:00"},
            ],
            "summary": "x",
        }
    )
    parsed = parse_output(reply)
    assert len(parsed.events) == 1
    assert not parsed.valid and "alien" in parsed.errors[0]


def test_parse_output_without_json():
    parsed = parse_output("I see a person.")
    assert parsed.events == [] and not parsed.valid


def test_clip_json_round_trip():
    clip = Clip(
        "c1",
        "synth",
        "cam",
        "train",
        [Frame(10.0, "a.jpg")],
        [Event("mail_delivered", 10, 12)],
        [Question("q", "yes_no", "Yes.", True)],
        {"k": 1},
    )
    assert Clip.from_json(json.loads(json.dumps(clip.to_json()))) == clip
