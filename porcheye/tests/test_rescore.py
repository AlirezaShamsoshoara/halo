import json

from porcheye.dataset import write_splits
from porcheye.eval.rescore import rescore
from porcheye.schema import Clip, Event, Frame, target_json


def test_rescore_scores_only_the_selected_log_rows(tmp_path):
    (tmp_path / "f.jpg").write_bytes(b"")
    event = Event("animal_passes", 10, 20, species="cat")
    clips = [
        Clip("a", "cct", "c1", "test", [Frame(10.0, "f.jpg"), Frame(20.0, "f.jpg")], [event]),
        Clip("b", "cct", "c2", "test", [Frame(float(t), "f.jpg") for t in range(20)], [event]),
    ]
    write_splits(clips, tmp_path / "ds")
    lines = [
        {"id": "a:log", "task": "log", "replies": [target_json([event], "s", None)]},
        {"id": "b:log", "task": "log", "replies": ["not json"]},
        {"id": "a:q0", "task": "qa_yes_no", "replies": ["Yes"]},
    ]
    predictions = tmp_path / "p.jsonl"
    predictions.write_text("".join(json.dumps(line) + "\n" for line in lines))
    everything = rescore(predictions, str(tmp_path / "ds"), "test", None, None)["overall"]
    short_only = rescore(predictions, str(tmp_path / "ds"), "test", None, 14)["overall"]
    assert everything["clips"] == 2 and everything["json_valid_rate"] == 0.5
    assert short_only["clips"] == 1 and short_only["event_f1"] == 1.0
