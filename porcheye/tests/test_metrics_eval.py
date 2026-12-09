import itertools
import json
import random

from PIL import Image

from porcheye.dataset import load_clips, write_clips
from porcheye.eval.run import main
from porcheye.metrics import grade_answer, match_events, min_cost_assignment, score_clip, summarize_scores
from porcheye.questions import candidate_questions
from porcheye.schema import Clip, Event, Frame, ParsedOutput


def test_match_events_pairs_same_type_within_window_optimally():
    gold = [Event("person_arrives", 100, 101), Event("person_arrives", 110, 111)]
    predicted = [Event("person_arrives", 108, 109), Event("person_arrives", 99, 100), Event("person_leaves", 100, 101)]
    assert sorted(match_events(predicted, gold)) == [(0, 1), (1, 0)]
    assert match_events([Event("person_arrives", 200, 201)], gold) == []


def test_score_clip_counts_hits_misses_and_extras():
    gold = [Event("package_delivered", 100, 110), Event("animal_passes", 300, 305, species="raccoon")]
    parsed = ParsedOutput(
        [
            Event("package_delivered", 104, 112),
            Event("vehicle_arrives", 50, 60),
            Event("animal_passes", 302, 303, species="Raccoon"),
        ],
        None,
        None,
        [],
    )
    score = score_clip(parsed, gold, "synth")
    assert score.tp == {"package_delivered": 1, "animal_passes": 1}
    assert score.fp == {"vehicle_arrives": 1} and not score.fn
    assert score.start_errors == [4, 2] and score.species_hits == 1


def test_grade_answer_by_kind():
    assert grade_answer("yes_no", "true", "Yes, at 14:02:13.")
    assert not grade_answer("yes_no", "false", "Yes.")
    assert grade_answer("count", "2", "2 people arrived.")
    assert grade_answer("count", "0", "None.")
    assert grade_answer("time", json.dumps(100.0), "00:01:50") and not grade_answer(
        "time", json.dumps(100.0), "00:02:30"
    )
    assert grade_answer("time", "null", "No package was delivered.") and not grade_answer(
        "time", "null", "At 00:01:00."
    )
    assert grade_answer("text", '"fox"', "A red fox.") and not grade_answer("text", '"fox"', "")


def test_false_alerts_only_count_empty_clips():
    quiet = score_clip(ParsedOutput([Event("person_arrives", 1, 2)], None, None, []), [], "s")
    busy = score_clip(ParsedOutput([], None, None, []), [Event("person_arrives", 1, 2)], "s")
    summary = summarize_scores([quiet, busy])
    assert summary["false_alert_rate"] == 1.0 and summary["empty_clips"] == 1
    assert summary["event_recall"] == 0.0


def _dataset(tmp_path):
    clips = []
    specs = {
        "delivery": [
            Event("package_delivered", 1010, 1020, actor="courier", object="box"),
            Event("person_leaves", 1025, 1027, actor="courier"),
        ],
        "quiet": [],
        "night": [Event("animal_passes", 1012, 1015, species="raccoon", zone="yard")],
    }
    for name, events in specs.items():
        frames = []
        for index in range(4):
            relative = f"test/frames/{name}/{index:03d}.jpg"
            (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 48), (index * 40, 80, 120)).save(tmp_path / relative)
            frames.append(Frame(1000.0 + 10 * index, relative))
        questions = candidate_questions(events, 1000, 1030, random.Random(name))[:2]
        clips.append(Clip(name, "synth", f"cam-{name}", "test", frames, events, questions))
    write_clips(clips, tmp_path, "test")
    return tmp_path


def test_load_clips_resolves_frames_under_the_root(tmp_path):
    root = _dataset(tmp_path)
    clips = load_clips(str(root), "test")
    assert len(clips) == 3 and all(frame.image.startswith(str(root)) for clip in clips for frame in clip.frames)


def test_eval_with_gold_replies_is_perfect(tmp_path, capsys):
    report = main(["--dataset", str(_dataset(tmp_path)), "--split", "test", "--backend", "gold"])
    overall = report["overall"]
    assert overall["event_f1"] == 1.0 and overall["qa_accuracy"] == 1.0
    assert overall["false_alert_rate"] == 0.0 and overall["json_valid_rate"] == 1.0
    assert json.loads(capsys.readouterr().out)["overall"]["clips"] == 3


def test_eval_with_empty_replies_misses_every_event(tmp_path, capsys):
    report = main(["--dataset", str(_dataset(tmp_path)), "--split", "test", "--backend", "empty"])
    assert report["overall"]["event_recall"] == 0.0
    assert report["overall"]["false_alert_rate"] == 0.0
    assert report["overall"]["qa_accuracy"] < 1.0


def test_min_cost_assignment_matches_brute_force_on_random_matrices():
    rng = random.Random(0)
    for _ in range(200):
        n, m = rng.randint(1, 5), rng.randint(1, 5)
        cost = [[rng.choice([rng.random() * 15, 1e9]) for _ in range(m)] for _ in range(n)]
        pairs = min_cost_assignment(cost)
        assert len(pairs) == min(n, m) and len({i for i, _ in pairs}) == len({j for _, j in pairs}) == len(pairs)
        if n <= m:
            best = min(sum(cost[i][j] for i, j in enumerate(perm)) for perm in itertools.permutations(range(m), n))
        else:
            best = min(sum(cost[i][j] for j, i in enumerate(perm)) for perm in itertools.permutations(range(n), m))
        assert abs(sum(cost[i][j] for i, j in pairs) - best) < 1e-6
