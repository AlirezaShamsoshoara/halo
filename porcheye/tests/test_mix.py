import json
from collections import Counter

import pytest

from porcheye.data.mix import mix_train, sft_records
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


def test_sft_records_store_messages_as_json_text():
    rows = sft_records(_clips("cct", 1))
    assert len(rows) == 1 and rows[0]["images"] == ["cct/0.jpg"]
    messages = json.loads(rows[0]["messages"])
    assert [m["role"] for m in messages] == ["user", "assistant"]
