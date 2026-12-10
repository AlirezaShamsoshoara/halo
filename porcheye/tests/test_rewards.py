import json

import pytest

from porcheye.records import prompt_rows
from porcheye.rewards import INVALID, ZOOM_COST, find_reward, log_reward, row_reward
from porcheye.schema import Clip, Event, Frame, Question, target_json

CAT = Event("animal_passes", 100, 110, actor="animal", zone="yard", species="cat")
CLIP = Clip(
    "c",
    "cct",
    "cam",
    "train",
    [Frame(100.0, "a.jpg"), Frame(110.0, "b.jpg")],
    [CAT],
    [Question("Did an animal pass?", "yes_no", "Yes.", True)],
)


def test_log_reward_orders_replies_by_quality():
    perfect = log_reward(target_json([CAT], "s", None), CLIP)
    wrong_species = log_reward(target_json([Event("animal_passes", 100, 110, species="dog")], "s", None), CLIP)
    late = log_reward(target_json([Event("animal_passes", 108, 118, species="cat")], "s", None), CLIP)
    missed = log_reward(target_json([], "s", None), CLIP)
    assert perfect == 1.0 > late > missed == 0.0 and perfect > wrong_species > missed
    assert log_reward("garbage", CLIP) == INVALID


def test_an_empty_clip_rewards_an_empty_log():
    empty = Clip("e", "cct", "cam", "train", [Frame(1.0, "a.jpg")], [])
    assert log_reward(target_json([], "Nothing happened.", None), empty) == 1.0
    assert log_reward(target_json([CAT], "s", None), empty) == 0.0


def test_row_reward_grades_questions_and_charges_zooms():
    log_row, question_row = prompt_rows(CLIP)
    assert row_reward(target_json([CAT], "s", None), log_row, CLIP, zooms=1) == pytest.approx(1.0 - ZOOM_COST)
    assert row_reward(target_json([CAT], "s", "Yes, at 00:01:40."), question_row, CLIP, zooms=0) == 1.0
    assert row_reward(target_json([CAT], "s", "No."), question_row, CLIP, zooms=0) == 0.0


def test_find_reward_is_the_box_overlap_and_charges_zooms():
    value = json.dumps({"category": "package", "frames": {"00:01:40": [[0, 0, 100, 100]]}})
    row = {"answer_kind": "locate", "answer_value_json": value, "question": "Show me the package."}
    half = '{"answer": "here", "evidence": {"time": "00:01:40", "box": [0, 0, 100, 50]}}'
    assert find_reward(half, "locate", value) == pytest.approx(0.5)
    assert row_reward(half, row, CLIP, zooms=1) == pytest.approx(0.5 - ZOOM_COST)
    assert find_reward("no json", "locate", value) == INVALID
