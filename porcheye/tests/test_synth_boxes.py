from PIL import Image, ImageDraw

from porcheye.synth.boxes import diff_box, moved_objects, state_objects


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


def test_moved_objects_flags_a_kept_object_the_edit_redrew():
    parent = _scene()
    ImageDraw.Draw(parent).rectangle((100, 320, 160, 380), fill=(200, 150, 60))
    kept = [{"label": "box", "box": [156, 666, 250, 792]}]
    added_elsewhere = parent.copy()
    ImageDraw.Draw(added_elsewhere).rectangle((450, 200, 520, 400), fill=(30, 30, 200))
    assert moved_objects(added_elsewhere, parent, kept) == []
    box_moved = _scene()
    ImageDraw.Draw(box_moved).rectangle((400, 320, 460, 380), fill=(200, 150, 60))
    assert moved_objects(box_moved, parent, kept) == ["box"]
