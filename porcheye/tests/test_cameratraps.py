import json

from porcheye.data.cameratraps import IMAGE_BASE, Burst, build_clips, build_plans, load_boxes, load_bursts, visits
from porcheye.schema import Frame


def _metadata(tmp_path):
    images, annotations = [], []
    categories = [{"id": 1, "name": "raccoon"}, {"id": 30, "name": "empty"}, {"id": 33, "name": "car"}]

    def add(seq, location, stamps, category):
        for frame, stamp in enumerate(stamps, start=1):
            image_id = f"{seq}-{frame}"
            images.append(
                {
                    "id": image_id,
                    "file_name": f"{image_id}.jpg",
                    "seq_id": seq,
                    "frame_num": frame,
                    "location": location,
                    "date_captured": stamp,
                }
            )
            annotations.append({"id": f"a-{image_id}", "image_id": image_id, "category_id": category})

    add("s1", "10", ["2013-10-04 22:00:00", "2013-10-04 22:00:00", "2013-10-04 22:00:01"], 1)
    add("s2", "10", ["2013-10-04 22:10:00", "2013-10-04 22:10:01"], 30)
    add("s3", "10", ["2013-10-04 22:20:00"], 1)
    add("s4", "10", ["2013-10-04 22:25:00"], 33)
    add("s5", "20", ["2013-10-05 03:00:00", "2013-10-05 03:00:01", "2013-10-05 03:00:02", "2013-10-05 03:00:03"], 30)
    add("s6", "20", ["bad date"], 1)
    path = tmp_path / "meta.json"
    path.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories, "info": {}}))
    return path


def test_load_bursts_labels_skips_and_spreads_shared_seconds(tmp_path):
    bursts = {burst.seq_id: burst for burst in load_bursts(_metadata(tmp_path))}
    assert set(bursts) == {"s1", "s2", "s3", "s5"}
    assert bursts["s1"].species == ("raccoon",) and bursts["s2"].species == ()
    assert [frame.time for frame in bursts["s1"].frames] == [79200.0, 79201.0, 79202.0]


def test_build_clips_strings_bursts_of_one_camera_and_day(tmp_path):
    clips = build_clips(
        load_bursts(_metadata(tmp_path)), test_locations={"20"}, seed=0, empty_share=0.5, require_boxes=False
    )
    by_camera = {clip.camera: clip for clip in clips}
    night = by_camera["cct-10"]
    assert len(night.frames) == 6 and night.frames[0].image == f"{IMAGE_BASE}/s1-1.jpg"
    assert [(e.type, e.start, e.end, e.species) for e in night.events] == [
        ("animal_passes", 79200.0, 79202.0, "raccoon"),
        ("animal_passes", 80400.0, 80400.0, "raccoon"),
    ]
    assert by_camera["cct-20"].split == "test" and by_camera["cct-20"].events == []
    assert night.split in {"train", "val"}


def test_build_plans_reads_cct_val_locations_as_our_test_split(tmp_path):
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"splits": {"train": ["20"], "val": ["10"]}}))
    clips = build_plans(_metadata(tmp_path), splits, None, seed=0)
    assert [(clip.camera, clip.split) for clip in clips] == [("cct-10", "test")]


def test_visits_merge_bursts_of_one_species_close_in_time():
    def burst(start, species):
        return Burst("1", f"s{start}", "d", (Frame(float(start), "a.jpg"), Frame(float(start + 2), "b.jpg")), species)

    events = visits([burst(0, ("raccoon",)), burst(20, ("raccoon",)), burst(100, ("raccoon",)), burst(110, ("fox",))])
    assert [(e.start, e.end, e.species) for e in events] == [
        (0, 22, "raccoon"),
        (100, 102, "raccoon"),
        (110, 112, "fox"),
    ]


def test_animal_clips_need_a_box_big_enough_to_see(tmp_path):
    meta = _metadata(tmp_path)

    def boxes_for(annotations):
        path = tmp_path / "boxes.json"
        images = [{"id": f"{s}-1", "file_name": f"{s}-1.jpg", "width": 2000, "height": 1000} for s in ("s1", "s3")]
        categories = [{"id": 1, "name": "raccoon"}]
        path.write_text(
            json.dumps({"images": images, "annotations": annotations, "categories": categories, "info": {}})
        )
        return load_boxes(path)

    seen = boxes_for(
        [
            {"id": "b1", "image_id": "s1-1", "category_id": 1, "bbox": [1000, 500, 200, 100]},
            {"id": "b3", "image_id": "s3-1", "category_id": 1, "bbox": [0, 0, 400, 200]},
        ]
    )
    assert seen["s1-1.jpg"] == [{"label": "raccoon", "box": [500, 500, 600, 600]}]
    night = next(
        c for c in build_clips(load_bursts(meta, seen), set(), seed=0, empty_share=0.5) if c.camera == "cct-10"
    )
    assert night.events and night.frames[0].objects == [{"label": "raccoon", "box": [500, 500, 600, 600]}]

    unboxed = boxes_for([{"id": "b1", "image_id": "s1-1", "category_id": 1, "bbox": [1000, 500, 200, 100]}])
    tiny = boxes_for(
        [
            {"id": "b1", "image_id": "s1-1", "category_id": 1, "bbox": [1000, 500, 200, 100]},
            {"id": "b3", "image_id": "s3-1", "category_id": 1, "bbox": [0, 0, 20, 10]},
        ]
    )
    for boxes in (unboxed, tiny):
        clips = build_clips(load_bursts(meta, boxes), set(), seed=0, empty_share=0.5)
        assert not any(c.events for c in clips if c.camera == "cct-10")
