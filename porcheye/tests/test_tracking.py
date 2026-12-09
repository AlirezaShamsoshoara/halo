import pytest
from PIL import Image

from porcheye import tracking


def test_flat_scalars_keep_every_number_under_its_path():
    report = {
        "overall": {"f1": 0.5, "per_type": {"animal_passes": {"f1": 1.0, "support": 3}}, "ci95": [0.1, 0.9]},
        "valid": True,
        "note": "x",
    }
    assert tracking.flat_scalars(report) == {
        "overall/f1": 0.5,
        "overall/per_type/animal_passes/f1": 1.0,
        "overall/per_type/animal_passes/support": 3,
        "valid": 1.0,
    }


def test_strip_puts_images_side_by_side_at_one_height():
    out = tracking.strip([Image.new("RGB", (200, 100)), Image.new("RGB", (100, 100))], height=50)
    assert out.size == (100 + 4 + 50, 50)


def test_a_run_asked_for_without_a_key_fails(monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="WANDB_API_KEY"):
        tracking.start_run("eval", "x", {})
