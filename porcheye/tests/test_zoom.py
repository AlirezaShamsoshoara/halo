import json

from PIL import Image

from porcheye.eval.backends import Conversation, Generation
from porcheye.eval.run import run_conversations
from porcheye.records import INSTRUCTION, prompt_rows, sft_rows
from porcheye.schema import Clip, Event, Frame, target_json
from porcheye.zoom import ZOOM_INSTRUCTION, ZoomRequest, clamp_box, crop, demonstration_target, expand_box, parse_zoom


def _clip(objects_at_second_frame):
    frames = [Frame(1000.0, "f0.jpg"), Frame(1010.0, "f1.jpg", objects_at_second_frame), Frame(1020.0, "f2.jpg")]
    return Clip("z1", "synthetic", "cam", "train", frames, [Event("package_delivered", 1010, 1010, object="box")])


def test_parse_zoom_reads_a_request_and_ignores_answers_and_junk():
    assert parse_zoom('{"tool": "zoom", "time": "00:16:50", "box": [100, 200, 300, 400]}') == ZoomRequest(
        "00:16:50", (100, 200, 300, 400)
    )
    assert parse_zoom(
        'Let me look.\n```json\n{"tool": "zoom", "time": "1:02:03", "box": [0, 0, 1200, 10]}\n```'
    ).box == (0, 0, 1000, 40)
    assert parse_zoom(target_json([], "Nothing happened.", None)) is None
    assert parse_zoom('{"tool": "zoom", "time": "noon", "box": [1, 2, 3, 4]}') is None
    assert parse_zoom('{"tool": "zoom", "time": "00:00:01", "box": [1, 2, 3]}') is None


def test_boxes_are_clamped_and_expanded_inside_the_frame():
    assert clamp_box((900, 950, 1100, 990)) == (900, 950, 1000, 990)
    assert expand_box((480, 480, 520, 520)) == (400, 400, 600, 600)
    assert expand_box((0, 0, 20, 20)) == (0, 0, 200, 200)


def test_crop_returns_the_region_enlarged():
    image = Image.new("RGB", (800, 600), "black")
    image.paste((255, 0, 0), (400, 300, 800, 600))
    out = crop(image, (500, 500, 1000, 1000))
    assert max(out.size) == 512 and out.getpixel((10, 10)) == (255, 0, 0)


def test_demonstration_targets_only_small_objects_in_the_frame_that_shows_them_largest():
    assert demonstration_target(_clip([{"label": "box", "box": [400, 400, 700, 700]}])) is None
    request = demonstration_target(_clip([{"label": "box", "box": [480, 480, 520, 520]}]))
    assert request == ZoomRequest("00:16:50", (400, 400, 600, 600))


def test_sft_log_row_zooms_on_a_small_object_and_question_rows_do_not():
    clip = _clip([{"label": "box", "box": [480, 480, 520, 520]}])
    log = sft_rows(clip)[0]
    roles = [m["role"] for m in log["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"] and log["zooms"] == 1
    assert json.loads(log["messages"][1]["content"]) == {
        "tool": "zoom",
        "time": "00:16:50",
        "box": [400, 400, 600, 600],
    }
    assert log["images"][-1] == {"crop_of": "f1.jpg", "box": [400, 400, 600, 600]}
    placeholders = sum(
        part["type"] == "image" for m in log["messages"] if isinstance(m["content"], list) for part in m["content"]
    )
    assert placeholders == len(log["images"]) == 4
    assert ZOOM_INSTRUCTION in INSTRUCTION
    assert sft_rows(clip, zoom=False)[0]["zooms"] == 0


class _Scripted:
    """Asks for one zoom on every conversation's first turn, then answers."""

    def __init__(self, first_reply):
        self.first_reply = first_reply
        self.seen_images = []

    def generate_many(self, conversations, seed):
        out = []
        for c in conversations:
            self.seen_images.append(len(c.images))
            text = self.first_reply if not c.turns else target_json(c.clip.events, "s", None)
            out.append(Generation(text, 5, 0.1))
        return out


def _conversation():
    clip = _clip([])
    row = prompt_rows(clip)[0]
    images = [Image.new("RGB", (64, 48), (i * 60, 0, 0)) for i in range(3)]
    return Conversation(row, clip, [dict(m) for m in row["messages"]], images)


def test_eval_loop_carries_out_a_zoom_and_then_takes_the_answer():
    backend = _Scripted('{"tool": "zoom", "time": "00:16:50", "box": [0, 0, 500, 500]}')
    conversation = _conversation()
    run_conversations(backend, [conversation], seed=0, max_zooms=2)
    assert len(conversation.turns) == 2 and backend.seen_images == [3, 4]
    assert [m["role"] for m in conversation.messages] == ["user", "assistant", "user"]


def test_eval_loop_ends_on_a_zoom_past_the_limit_or_for_an_unknown_time():
    backend = _Scripted('{"tool": "zoom", "time": "00:16:50", "box": [0, 0, 500, 500]}')
    conversation = _conversation()
    run_conversations(backend, [conversation], seed=0, max_zooms=0)
    assert len(conversation.turns) == 1 and parse_zoom(conversation.turns[0].text) is not None
    lost = _conversation()
    run_conversations(
        _Scripted('{"tool": "zoom", "time": "05:00:00", "box": [0, 0, 500, 500]}'), [lost], seed=0, max_zooms=2
    )
    assert len(lost.turns) == 1
