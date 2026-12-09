"""The demo's gallery: a dozen test clips with ground truth and the saved replies of the base and trained models.

    modal run porcheye/serve/gallery.py --base-tag base-qwen3.5-9b --model-tag <final eval tag>

Writes /data/gallery/{gallery.json, <clip id>/<n>.jpg, <clip id>/zoom-<n>.jpg} on the data volume, in the shape the
Lovable app reads. Clips are picked by a fixed rule (one per listed scenario, first by id), never by how well a model
did on them.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import modal
from PIL import Image

from porcheye.dataset import load_clips
from porcheye.schema import Clip, format_clock, parse_output
from porcheye.zoom import crop, parse_zoom

RUNS = Path("/mnt/halo")
OUT = Path("/data/gallery")
SCENARIOS = [
    ("Delivery, then a pickup", lambda c: c.meta.get("template") == "delivery_then_pickup"),
    ("Two deliveries (held-out scenario)", lambda c: c.meta.get("template") == "two_deliveries"),
    ("Visitor, then the mail (held-out scenario)", lambda c: c.meta.get("template") == "visitor_then_mail"),
    ("Package left while a cat passes (held-out scenario)", lambda c: c.meta.get("template") == "delivery_and_animal"),
    ("Someone waits for a package", lambda c: c.meta.get("template") == "pickup_waiting"),
    ("A car pulls in and leaves", lambda c: c.meta.get("template") == "vehicle_visit"),
    ("Quiet porch, traffic on the street", lambda c: c.meta.get("template") == "quiet"),
    ("Animal at night (synthetic)", lambda c: c.meta.get("template") == "animal" and c.meta.get("night")),
    (
        "Wildlife camera at night",
        lambda c: c.source == "cct" and c.events and (c.frames[0].time < 5 * 3600 or c.frames[0].time > 20 * 3600),
    ),
    ("Wildlife camera by day", lambda c: c.source == "cct" and c.events and 9 * 3600 < c.frames[0].time < 16 * 3600),
    (
        "Real camera: someone comes and goes",
        lambda c: c.source == "meva" and {e.type for e in c.events} >= {"person_arrives", "person_leaves"},
    ),
    (
        "Real camera: a bag put down or picked up",
        lambda c: c.source == "meva" and any(e.type.startswith("package") for e in c.events),
    ),
]

app = modal.App("porcheye-gallery")
data = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
runs = modal.Volume.from_name("porcheye-runs", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pillow", "numpy", "scipy", "huggingface_hub")
    .add_local_python_source("porcheye")
)


def _jpeg(picture: Image.Image) -> bytes:
    buffer = io.BytesIO()
    picture.convert("RGB").save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def _result(model: str, replies: list[str], clip: Clip, folder: Path, frames: list[Image.Image]) -> dict:
    """A saved eval reply in the demo API's response shape, its zoom crops cut again from the frames."""
    zooms = []
    stamps = [format_clock(f.time) for f in sorted(clip.frames, key=lambda f: f.time)]
    for index, text in enumerate(replies[:-1]):
        request = parse_zoom(text)
        if request is None or request.time not in stamps:
            continue
        cut = crop(frames[stamps.index(request.time)], request.box)
        name = f"{model}-zoom-{index}.jpg"
        (folder / name).write_bytes(_jpeg(cut))
        zooms.append({"time": request.time, "box": list(request.box), "crop_url": f"gallery/{clip.id}/{name}"})
    parsed = parse_output(replies[-1])
    return {
        "model": model,
        "events": [e.to_output() for e in parsed.events],
        "summary": parsed.summary,
        "answer": parsed.answer,
        "zooms": zooms,
        "valid": parsed.valid,
        "errors": parsed.errors,
    }


@app.function(
    image=image,
    volumes={"/data": data, str(RUNS): runs},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=3600,
)
def build(dataset: str, base_tag: str, model_tag: str, links: dict) -> dict:
    """Pick the gallery clips, write their frames and both models' saved results; returns the picks."""
    runs.reload()
    clips = load_clips(dataset, "test")

    def replies(tag: str) -> dict[str, list[str]]:
        path = RUNS / "evals" / tag / "test-seed0.predictions.jsonl"
        return {r["id"]: r["replies"] for r in map(json.loads, path.read_text().splitlines()) if r["task"] == "log"}

    base, trained = replies(base_tag), replies(model_tag)
    shutil.rmtree(OUT, ignore_errors=True)
    entries = []
    for label, wanted in SCENARIOS:
        clip = next((c for c in sorted(clips, key=lambda c: c.id) if wanted(c) and f"{c.id}:log" in trained), None)
        if clip is None:
            continue
        folder = OUT / clip.id
        folder.mkdir(parents=True)
        frames = [Image.open(f.image).convert("RGB") for f in sorted(clip.frames, key=lambda f: f.time)]
        for index, frame in enumerate(frames):
            frame.thumbnail((768, 768))
            (folder / f"{index:02d}.jpg").write_bytes(_jpeg(frame))
        entries.append(
            {
                "id": clip.id,
                "label": label,
                "source": {"synthetic": "Synthetic", "cct": "Camera traps", "meva": "MEVA"}[clip.source],
                "frames": [
                    {"time": format_clock(f.time), "image": f"gallery/{clip.id}/{i:02d}.jpg"}
                    for i, f in enumerate(sorted(clip.frames, key=lambda f: f.time))
                ],
                "ground_truth": {"events": [e.to_output() for e in clip.events]},
                "results": {
                    "base": _result("base", base[f"{clip.id}:log"], clip, folder, frames),
                    "porcheye": _result("porcheye", trained[f"{clip.id}:log"], clip, folder, frames),
                },
            }
        )
    (OUT / "gallery.json").write_text(json.dumps({"links": links, "clips": entries}, indent=1))
    data.commit()
    return {"clips": [(e["id"], e["label"]) for e in entries]}


@app.local_entrypoint()
def main(base_tag: str, model_tag: str, dataset: str, links: str = "{}") -> None:
    sys.stdout.write(json.dumps(build.remote(dataset, base_tag, model_tag, json.loads(links)), indent=1) + "\n")
