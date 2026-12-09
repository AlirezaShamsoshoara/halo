import random

import numpy as np
from PIL import Image

from porcheye.synth.photometric import infrared, jitter
from porcheye.synth.verify import judge_prompt, parse_verdict


def test_jitter_keeps_size_and_changes_pixels_reproducibly():
    image = Image.new("RGB", (64, 48), (120, 130, 140))
    a, b = jitter(image, random.Random(3)), jitter(image, random.Random(3))
    assert a.size == image.size and np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(image))


def test_infrared_is_grey():
    out = np.asarray(infrared(Image.new("RGB", (64, 48), (200, 40, 40)), random.Random(0)))
    assert out.shape == (48, 64, 3) and (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()


def test_parse_verdict():
    assert parse_verdict('{"missing": [], "unexpected": [], "photorealistic": true}').ok
    assert not parse_verdict('```json\n{"missing": ["a cardboard box"], "unexpected": []}\n```').ok
    assert parse_verdict('{"missing": [], "unexpected": ["a cat"]}').unexpected == ("a cat",)
    assert not parse_verdict('{"missing": [], "unexpected": [], "photorealistic": false}').ok
    assert not parse_verdict("looks fine to me").ok
    misplaced = parse_verdict(
        '{"missing": [], "misplaced": ["a person walking past on the sidewalk"], "unexpected": []}'
    )
    assert not misplaced.ok and misplaced.misplaced == ("a person walking past on the sidewalk",)


def test_judge_prompt_lists_expected_items_or_says_empty():
    assert "- a cardboard box on the doormat" in judge_prompt(["a cardboard box on the doormat"])
    assert "empty" in judge_prompt([])
