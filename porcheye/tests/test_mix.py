import json
from collections import Counter

import pytest
from PIL import Image

from porcheye.data.mix import mix_train, per_turn_rows, sft_records
from porcheye.schema import Clip, Event, Frame


def _clips(source, count):
    return [
        Clip(
            f"{source}-{i}",
            source,
            "cam",
            "train",
            [Frame(10.0, f"{source}/{i}.jpg")],
            [Event("person_arrives", 10, 10)],
        )
        for i in range(count)
    ]


def test_mix_train_follows_weights_and_never_refills():
    sources = {"synthetic": _clips("synthetic", 100), "cct": _clips("cct", 100), "meva": _clips("meva", 5)}
    picked = mix_train(sources, {"synthetic": 0.5, "cct": 0.3, "meva": 0.2}, total=100, seed=0)
    assert Counter(clip.source for clip in picked) == {"synthetic": 50, "cct": 30, "meva": 5}
    assert [c.id for c in picked] == [
        c.id for c in mix_train(sources, {"synthetic": 0.5, "cct": 0.3, "meva": 0.2}, total=100, seed=0)
    ]
    with pytest.raises(ValueError):
        mix_train(sources, {"other": 1.0}, total=10, seed=0)


def test_sft_records_store_messages_as_json_text(tmp_path):
    rows = sft_records(_clips("cct", 1), tmp_path / "crops")
    assert len(rows) == 1 and rows[0]["images"] == ["cct/0.jpg"] and rows[0]["zooms"] == 0
    messages = json.loads(rows[0]["messages"])
    assert [m["role"] for m in messages] == ["user", "assistant"]


def test_sft_records_cut_zoom_crops_into_files(tmp_path):
    frame_path = tmp_path / "f.jpg"
    Image.new("RGB", (320, 240), "white").save(frame_path)
    clip = Clip(
        "c",
        "synthetic",
        "cam",
        "train",
        [Frame(10.0, str(frame_path), [{"label": "box", "box": [480, 480, 520, 520]}])],
        [Event("package_delivered", 10, 10)],
    )
    row = sft_records([clip], tmp_path / "crops", max_questions=0)[0]
    assert row["zooms"] == 1 and row["images"][0] == str(frame_path)
    with Image.open(row["images"][1]) as cropped:
        assert max(cropped.size) == 512


def test_per_turn_rows_end_each_row_on_one_assistant_turn():
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "find"}]},
        {"role": "assistant", "content": '{"tool": "zoom"}'},
        {"role": "user", "content": [{"type": "text", "text": "crop"}, {"type": "image"}]},
        {"role": "assistant", "content": '{"answer": "x"}'},
    ]
    record = {
        "id": "r",
        "task": "find_locate",
        "zooms": 1,
        "messages": json.dumps(messages),
        "images": ["f.jpg", "c.jpg"],
    }
    zoom, answer = per_turn_rows([record])
    assert zoom["id"] == "r:turn0" and json.loads(zoom["messages"])[-1]["content"] == '{"tool": "zoom"}'
    assert zoom["images"] == ["f.jpg"] and answer["images"] == ["f.jpg", "c.jpg"] and answer["id"] == "r"
