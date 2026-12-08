import io
import random

from PIL import Image, ImageDraw

from porcheye.dedup import hamming, near_duplicate_pairs, ngram_overlap, phash
from porcheye.keyframes import select_times, to_jpeg
from porcheye.questions import candidate_questions, sample_questions
from porcheye.records import INSTRUCTION, prompt_rows, sft_rows, summarize
from porcheye.schema import Clip, Event, Frame, parse_output


def _clip(events, questions=()):
    frames = [Frame(1000.0 + 10 * index, f"f{index}.jpg") for index in range(4)]
    return Clip("clip1", "synth", "cam1", "train", frames[::-1], list(events), list(questions))


def test_select_times_keeps_every_event_boundary_and_respects_count():
    events = [Event("package_delivered", 30, 40), Event("person_leaves", 55, 58)]
    times = select_times(0, 100, events, count=8)
    assert len(times) == 8
    assert {30, 40, 55, 58} <= set(times)
    assert times == sorted(times)


def test_select_times_thins_boundaries_when_slots_run_out():
    events = [Event("person_arrives", t, t + 1) for t in range(0, 100, 5)]
    times = select_times(0, 100, events, count=6)
    assert len(times) == 6


def test_to_jpeg_downscales_longest_side():
    data = to_jpeg(Image.new("RGB", (1920, 1080), "white"), max_side=768)
    image = Image.open(io.BytesIO(data))
    assert image.format == "JPEG" and max(image.size) == 768


def test_questions_answer_from_events():
    events = [
        Event("package_delivered", 100, 110, actor="courier", object="box"),
        Event("animal_passes", 200, 205, species="fox"),
    ]
    by_text = {q.text: q for q in candidate_questions(events, 0, 300, random.Random(0))}
    assert by_text["Was a package delivered?"].answer == "Yes, at 00:01:40."
    assert by_text["Is a package still waiting at the door at the end of the clip?"].value is True
    assert by_text["What animal passed by?"].answer == "fox"
    assert by_text["How many vehicles arrived?"].value == 0


def test_sample_questions_mixes_positive_and_negative():
    events = [Event("package_delivered", 100, 110)]
    picked = sample_questions(events, 0, 300, random.Random(1), count=4)
    assert len(picked) == 4 and len({q.text for q in picked}) == 4
    assert any(q.value in (False, None, 0) for q in picked) and any(q.value not in (False, None, 0) for q in picked)


def test_summary_states_events_in_order():
    summary = summarize(
        [
            Event("person_leaves", 200, 201, actor="courier", zone="front_door"),
            Event("package_delivered", 100, 105, actor="courier", object="box", zone="porch"),
        ]
    )
    assert summary == "A courier left a box at the porch at 00:01:40. A courier left the front door at 00:03:20."
    assert summarize([Event("person_arrives", 30, 30)]) == "A person arrived at 00:00:30."
    assert summarize([]) == "Nothing happened."


def test_sft_rows_pair_stamps_with_images_in_time_order():
    events = [Event("package_delivered", 1010, 1020, actor="courier", object="box")]
    questions = candidate_questions(events, 1000, 1030, random.Random(0))[:2]
    rows = sft_rows(_clip(events, questions))
    assert [row["task"] for row in rows] == ["log", "qa_yes_no", "qa_time"]
    log = rows[0]
    content = log["messages"][0]["content"]
    assert [part["type"] for part in content[:4]] == ["text", "image", "text", "image"]
    assert content[0]["text"] == "[00:16:40]" and log["images"][0] == "f0.jpg"
    assert sum(part["type"] == "image" for part in content) == len(log["images"])
    assert content[-1]["text"] == INSTRUCTION
    parsed = parse_output(log["messages"][1]["content"])
    assert parsed.valid and parsed.events == events
    assert parse_output(rows[1]["messages"][1]["content"]).answer == "Yes, at 00:16:50."
    assert "Question:" in rows[1]["messages"][0]["content"][-1]["text"]


def test_prompt_rows_have_no_assistant_turn():
    rows = prompt_rows(_clip([]))
    assert len(rows) == 1 and [m["role"] for m in rows[0]["messages"]] == ["user"]


def _scene(seed):
    rng = random.Random(seed)
    image = Image.new("RGB", (640, 360), (rng.randrange(256), rng.randrange(256), rng.randrange(256)))
    draw = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = rng.randrange(600), rng.randrange(320)
        box = (x, y, x + rng.randrange(40, 200), y + rng.randrange(40, 160))
        fill = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        (draw.rectangle if rng.random() < 0.5 else draw.ellipse)(box, fill=fill)
    return image


def test_phash_finds_a_recompressed_copy_but_not_a_different_scene():
    scene = _scene(0)
    copy = Image.open(io.BytesIO(to_jpeg(scene, max_side=320, quality=60)))
    others = [_scene(seed) for seed in range(1, 6)]
    hashes = [phash(scene), phash(copy), *(phash(other) for other in others)]
    assert hamming(hashes[0], hashes[1]) <= 4
    pairs = near_duplicate_pairs([hashes[0]], hashes[1:])
    assert [(left, right) for left, right, _ in pairs] == [(0, 0)]


def test_ngram_overlap():
    train = ["a courier left a box at the front door at noon"]
    assert (
        ngram_overlap(train, ["a courier left a box at the front door at noon today", "nothing to see here"], n=8)
        == 0.5
    )
