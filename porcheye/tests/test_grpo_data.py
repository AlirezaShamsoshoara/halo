from PIL import Image

from porcheye.eval.backends import Generation
from porcheye.rewards import ZOOM_COST
from porcheye.schema import Clip, Event, Frame, Question, target_json
from porcheye.train.grpo_data import group_stats, sample_groups, select_rows


class _Alternating:
    """Answers right on even seeds; on odd seeds asks for a zoom first, then answers right."""

    def generate_many(self, conversations, seed):
        out = []
        for c in conversations:
            if (seed // 1000) % 2 and not c.turns:
                out.append(Generation('{"tool": "zoom", "time": "00:01:40", "box": [0, 0, 500, 500]}', 5, 0.1))
            else:
                out.append(Generation(target_json(c.clip.events, "s", None), 5, 0.1))
        return out


def _clip(tmp_path, name):
    path = tmp_path / f"{name}.jpg"
    Image.new("RGB", (64, 48)).save(path)
    event = Event("animal_passes", 100, 110, species="cat")
    return Clip(
        name,
        "cct",
        "cam",
        "train",
        [Frame(100.0, str(path)), Frame(110.0, str(path))],
        [event],
        [Question("q?", "yes_no", "Yes.", True)],
    )


def test_groups_carry_first_replies_with_zoom_charged_rewards(tmp_path):
    clips = {"cct": [_clip(tmp_path, f"c{i}") for i in range(3)]}
    items = select_rows(clips, {"cct": 1.0}, total=3, question_share=0.0, seed=0)
    assert len(items) == 3 and all(row["question"] is None for row, _ in items)
    groups = sample_groups(_Alternating(), items, samples=2, seed=0, max_zooms=2)
    group = groups[0]
    assert group["zooms"] == [0, 1] and group["rewards"][0] == 1.0
    assert abs(group["rewards"][1] - (1.0 - ZOOM_COST)) < 1e-9
    assert group["completions"][1][0]["content"].startswith('{"tool": "zoom"')
    assert len(group["images"]) == 2 and group["prompt"][0]["role"] == "user"
    stats = group_stats(groups)
    assert stats["all"]["groups_with_signal"] == 3 and stats["all"]["zoom_rate"] == 0.5


def test_forced_zooms_add_the_demonstration_request_scored_by_the_answer_after_it(tmp_path):
    clip = _clip(tmp_path, "z")
    small = [{"label": "cat", "box": [480, 480, 520, 520]}]
    clip = type(clip)(
        clip.id,
        clip.source,
        clip.camera,
        clip.split,
        [type(clip.frames[0])(100.0, clip.frames[0].image, small), clip.frames[1]],
        clip.events,
        clip.questions,
    )
    items = select_rows({"cct": [clip]}, {"cct": 1.0}, total=1, question_share=0.0, seed=0)
    groups = sample_groups(_Alternating(), items, samples=1, seed=0, max_zooms=2, forced_zooms=1)
    group = groups[0]
    assert len(group["completions"]) == 2 and group["zooms"] == [0, 1]
    assert group["completions"][1][0]["content"] == '{"tool": "zoom", "time": "00:01:40", "box": [400, 400, 600, 600]}'
    assert abs(group["rewards"][1] - (1.0 - ZOOM_COST)) < 1e-9
