"""The train/eval overlap check the judges run, run first: test keyframes that nearly duplicate a training one.

    modal run porcheye/data/overlap.py --datasets porcheye-synth-v1a,porcheye-synth-v1b,porcheye-cct,porcheye-meva

For each source it reports how many test clips have any keyframe within `MAX_BITS` of a training keyframe's
perceptual hash. Question wording comes from shared templates by design, so only the frames can leak an item.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import modal
from PIL import Image

from porcheye.dataset import load_clips
from porcheye.dedup import near_duplicate_pairs, phash

MAX_BITS = 6
DATA = Path("/data")
OVERLAP_REPORT = DATA / "reports" / "overlap.json"  # publish.py leaves its flagged test clips out

app = modal.App("porcheye-overlap")
volume = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pillow", "numpy", "scipy", "pyyaml")
    .add_local_python_source("porcheye")
)


def _hash(path: str) -> int:
    with Image.open(path) as frame:
        return phash(frame)


def source_overlap(dataset: str) -> dict:
    root = DATA / "datasets" / dataset
    splits = {s: load_clips(str(root), s) for s in ("train", "test") if (root / s / "clips.jsonl").exists()}
    paths = {s: [(clip.id, f.image) for clip in clips for f in clip.frames] for s, clips in splits.items()}
    with ProcessPoolExecutor() as pool:
        hashes = {s: list(pool.map(_hash, [p for _, p in rows], chunksize=64)) for s, rows in paths.items()}
    pairs = near_duplicate_pairs(hashes["train"], hashes["test"], MAX_BITS)
    flagged = {paths["test"][right][0] for _, right, _ in pairs}
    return {
        "train_clips": len(splits["train"]),
        "test_clips": len(splits["test"]),
        "test_clips_with_a_near_duplicate_frame": len(flagged),
        "near_duplicate_frame_pairs": len(pairs),
        "flagged_test_clips": sorted(flagged),
    }


@app.function(image=image, volumes={"/data": volume}, cpu=16, memory=32768, timeout=3 * 3600)
def check(datasets: list[str]) -> dict:
    volume.reload()
    report = {name: source_overlap(name) for name in datasets}
    out = OVERLAP_REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    volume.commit()
    return report


@app.local_entrypoint()
def main(datasets: str) -> None:
    report = check.remote([name.strip() for name in datasets.split(",")])
    summary = {name: {k: v for k, v in r.items() if k != "flagged_test_clips"} for name, r in report.items()}
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")
