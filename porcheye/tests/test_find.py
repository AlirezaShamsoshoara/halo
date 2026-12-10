import json
import random

from PIL import Image

from porcheye.dataset import write_splits
from porcheye.eval.backends import Generation
from porcheye.eval.run import evaluate_find, parse_args
from porcheye.find import category, demonstration, find_questions, find_rows, iou, score_find, summarize_find, targets
from porcheye.schema import Clip, Event, Frame


def _clip(source="synthetic"):
    frames = [
        Frame(100.0, "a.jpg", [{"label": "a cardboard box on the doormat", "box": [400, 600, 460, 660]}]),
        Frame(
            110.0,
            "b.jpg",
            [
                {"label": "a cardboard box on the doormat", "box": [400, 600, 470, 670]},
                {"label": "a fox crossing the front yard", "box": [100, 500, 300, 700]},
            ],
        ),
        Frame(120.0, "c.jpg", []),
    ]
    return Clip("c1", source, "cam", "train", frames, [Event("package_delivered", 100, 100)])


def test_categories_and_targets_group_boxes_by_frame():
    assert category("a cardboard box on the doormat") == "package"
    assert category("a delivery courier in a uniform walking up") == "person"
    assert category("a car driving past on the street in the background") is None
    assert category("opossum") == "opossum" and category("a fox crossing the front yard") == "fox"
    found = targets(_clip())
    assert set(found) == {"package", "fox"} and set(found["package"]) == {"00:01:40", "00:01:50"}


def test_questions_rows_and_demonstrations():
    clip = _clip()
    questions = find_questions(clip, random.Random(0), count=2)
    kinds = {q.kind for q in questions}
    assert {"locate", "identify"} <= kinds
    clip = Clip(clip.id, clip.source, clip.camera, clip.split, clip.frames, clip.events, questions)
    rows = find_rows(clip)
    assert len(rows) == len(questions) and rows[0]["images"] == ["a.jpg", "b.jpg", "c.jpg"]
    package = next(q for q in questions if q.kind == "locate")
    zoom, reply = demonstration(clip, package)
    assert reply["evidence"]["time"] == "00:01:50" and zoom is not None and zoom["time"] == "00:01:50"


def test_score_find_rewards_overlap_in_a_frame_that_shows_it():
    value = json.dumps({"category": "package", "frames": {"00:01:40": [[400, 600, 460, 660]]}})
    exact = score_find(
        '{"answer": "here", "evidence": {"time": "00:01:40", "box": [400, 600, 460, 660]}}', "locate", value
    )
    wrong_frame = score_find(
        '{"answer": "here", "evidence": {"time": "00:02:00", "box": [400, 600, 460, 660]}}', "locate", value
    )
    assert exact["hit"] and exact["iou"] == 1.0 and not wrong_frame["frame_ok"] and wrong_frame["iou"] == 0.0
    assert not score_find("nope", "locate", value)["valid"]
    absent = json.dumps({"category": "vehicle"})
    assert score_find('{"answer": "Not visible.", "evidence": null}', "absent", absent)["correct"]
    animal = json.dumps({"category": "animal", "species": "fox", "frames": {"00:01:50": [[100, 500, 300, 700]]}})
    assert score_find(
        '{"answer": "A fox.", "evidence": {"time": "00:01:50", "box": [100, 500, 300, 700]}}', "identify", animal
    )["correct"]
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_summarize_find_splits_small_and_large_targets():
    rows = [
        {
            "valid": True,
            "iou": 0.7,
            "frame_ok": True,
            "hit": True,
            "species_ok": None,
            "correct": True,
            "kind": "locate",
            "area": 0.005,
            "zooms": 1,
            "source": "cct",
        },
        {
            "valid": True,
            "iou": 0.1,
            "frame_ok": True,
            "hit": False,
            "species_ok": None,
            "correct": False,
            "kind": "locate",
            "area": 0.2,
            "zooms": 0,
            "source": "cct",
        },
    ]
    report = summarize_find(rows)
    assert report["small_targets"]["hit_rate"] == 1.0 and report["large_targets"]["hit_rate"] == 0.0
    assert report["overall"]["zoom_rate"] == 0.5


def test_find_eval_zooms_into_the_full_resolution_copy(tmp_path):
    for name, size in (("o.jpg", (96, 72)), ("f.jpg", (640, 480))):
        Image.new("RGB", size, "gray").save(tmp_path / name)
    question = find_questions(_clip(), random.Random(0), count=2)
    frames = [
        Frame(t, "o.jpg", f.objects, "f.jpg") for t, f in zip((100.0, 110.0, 120.0), _clip().frames, strict=True)
    ]
    write_splits([Clip("c1", "synthetic", "cam", "test", frames, [], question)], tmp_path / "ds")
    for path in ("o.jpg", "f.jpg"):
        (tmp_path / "ds" / path).write_bytes((tmp_path / path).read_bytes())
    seen = []

    class Zoomer:
        def generate_many(self, conversations, seed):
            out = []
            for c in conversations:
                if not c.turns:
                    out.append(Generation('{"tool": "zoom", "time": "00:01:50", "box": [0, 0, 1000, 1000]}', 5, 0.1))
                else:
                    seen.append(c.images[-1].size)
                    out.append(
                        Generation(
                            '{"answer": "here", "evidence": {"time": "00:01:50", "box": [400, 600, 470, 670]}}', 5, 0.1
                        )
                    )
            return out

    report = evaluate_find(
        parse_args(["--dataset", str(tmp_path / "ds"), "--task", "find", "--backend", "gold"]), Zoomer()
    )
    assert seen and all(max(size) == 512 for size in seen)
    assert report["overall"]["zoom_rate"] == 1.0 and report["overall"]["rows"] == len(question)
