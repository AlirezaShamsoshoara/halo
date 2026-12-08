from PIL import Image, ImageDraw

from porcheye.synth.boxes import diff_box, state_objects


def _scene():
    image = Image.new("RGB", (640, 480), (120, 130, 140))
    ImageDraw.Draw(image).rectangle((0, 300, 640, 480), fill=(90, 80, 70))
    return image


def test_diff_box_finds_the_drawn_object_and_ignores_a_faint_global_shift():
    parent = _scene()
    edited = parent.point(lambda v: min(255, v + 6))
    ImageDraw.Draw(edited).rectangle((320, 240, 384, 300), fill=(200, 150, 60))
    x0, y0, x1, y1 = diff_box(edited, parent)
    assert abs(x0 - 500) <= 15 and abs(y0 - 500) <= 15 and abs(x1 - 600) <= 15 and abs(y1 - 625) <= 15
    assert diff_box(parent.point(lambda v: min(255, v + 6)), parent) is None


def test_state_objects_walk_the_edit_chain_back_to_the_base():
    parents = {("box",): (), ("box", "courier"): ("box",), ("cat",): ()}
    boxes = {("box",): [100, 100, 200, 200], ("box", "courier"): [500, 100, 700, 900], ("cat",): None}
    assert state_objects(("box", "courier"), parents, boxes) == [
        {"label": "box", "box": [100, 100, 200, 200]},
        {"label": "courier", "box": [500, 100, 700, 900]},
    ]
    assert state_objects(("cat",), parents, boxes) == []
    assert state_objects((), parents, boxes) == []
