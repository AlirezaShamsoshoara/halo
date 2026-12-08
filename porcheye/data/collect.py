"""Build clip plans from public annotations and collect their frames, all on Modal, into the `porcheye-data` Volume.

    modal run porcheye/data/collect.py::plan --source cct
    modal run porcheye/data/collect.py::collect --plans cct --dataset cct-v1 --max-clips 3000

`plan` reads a source's public annotations and writes `/data/plans/<source>.jsonl`: clips whose frames are
image URLs (Caltech Camera Traps) or `<video URL>#t=<seconds>` (MEVA). `collect` downloads or extracts each
frame, downscales it to 768 px and writes `<split>/frames/<clip id>/<index>.jpg` and the split indexes under
`/data/datasets/<dataset>`. A clip with a frame that fails is dropped, not half-written. The machine that runs
`modal run` only submits the jobs and prints their counts.
"""

from __future__ import annotations

import io
import json
import logging
import random
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from PIL import Image

from porcheye.data.cameratraps import METADATA_URL, SPLITS_URL, build_plans
from porcheye.data.meva import FPS, RAW_BASE, list_activity_paths, plan_paths
from porcheye.dataset import write_splits
from porcheye.keyframes import extract_frames, to_jpeg
from porcheye.schema import Clip

DATA = Path("/data")
PLANS = DATA / "plans"
SOURCES = ("cct", "meva")
logger = logging.getLogger(__name__)

app = modal.App("porcheye-collect")
volume = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("pillow", "numpy", "scipy", "pyyaml")
    .add_local_python_source("porcheye")
)


def _download(url: str, attempts: int = 3) -> bytes:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def _source_plans(source: str, seed: int) -> list[Clip]:
    if source == "cct":
        with tempfile.TemporaryDirectory() as tmp:
            metadata, splits = Path(tmp) / "metadata.json.zip", Path(tmp) / "splits.json"
            metadata.write_bytes(_download(METADATA_URL))
            splits.write_bytes(_download(SPLITS_URL))
            return build_plans(metadata, splits, seed)
    paths = list_activity_paths()
    with ThreadPoolExecutor(max_workers=16) as pool:
        texts = pool.map(lambda path: _download(f"{RAW_BASE}/{path}").decode("utf-8"), paths)
        by_path = dict(zip(paths, texts, strict=True))
    return plan_paths(paths, by_path.__getitem__, seed)


@app.function(image=image, volumes={"/data": volume}, timeout=3600, cpu=4, memory=16384)
def plan_source(source: str, seed: int = 0) -> dict:
    """Write `/data/plans/<source>.jsonl` from the source's public annotations; returns counts only."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; choose one of {SOURCES}")
    clips = _source_plans(source, seed)
    PLANS.mkdir(parents=True, exist_ok=True)
    path = PLANS / f"{source}.jsonl"
    path.write_text("".join(json.dumps(clip.to_json()) + "\n" for clip in clips), encoding="utf-8")
    volume.commit()
    return {
        "plans": str(path),
        "clips": len(clips),
        "by_split": dict(sorted(Counter(clip.split for clip in clips).items())),
        "events": sum(len(clip.events) for clip in clips),
        "cameras": len({clip.camera for clip in clips}),
    }


@app.function(image=image, volumes={"/data": volume}, timeout=3600, max_containers=32, retries=1)
def fetch_chunk(dataset: str, clips: list[dict]) -> list[dict]:
    root = DATA / "datasets" / dataset
    done = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for clip in clips:
            urls = [frame["image"] for frame in clip["frames"]]
            try:
                blobs = list(pool.map(_download, urls))
            except OSError as error:
                logger.warning("dropping %s: %s", clip["id"], error)
                continue
            frames = []
            for index, (frame, blob) in enumerate(zip(clip["frames"], blobs, strict=True)):
                relative = f"{clip['split']}/frames/{clip['id']}/{index:03d}.jpg"
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_bytes(to_jpeg(Image.open(io.BytesIO(blob)), max_side=768, quality=88))
                frames.append({"time": frame["time"], "image": relative})
            done.append({**clip, "frames": frames, "meta": {**clip.get("meta", {}), "frame_sources": urls}})
    volume.commit()
    return done


@app.function(image=image, volumes={"/data": volume}, timeout=3600, max_containers=16, retries=1)
def extract_video(dataset: str, video_url: str, clips: list[dict]) -> list[dict]:
    """Download one video once and pull every planned frame of its clips out of it."""
    root = DATA / "datasets" / dataset
    done = []
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / Path(video_url).name
        try:
            urllib.request.urlretrieve(video_url, video)
        except OSError as error:
            logger.warning("dropping %d clips of %s: %s", len(clips), video_url, error)
            return []
        probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate"]
        rate = subprocess.run([*probe, "-of", "csv=p=0", str(video)], check=True, capture_output=True, text=True)
        numerator, _, denominator = rate.stdout.strip().partition("/")
        if abs(float(numerator) / float(denominator or 1) - FPS) > 0.5:
            raise RuntimeError(f"{video_url} runs at {rate.stdout.strip()} fps; the plans assume {FPS}")
        for clip in clips:
            offsets = [float(frame["image"].rsplit("#t=", 1)[1]) for frame in clip["frames"]]
            out_dir = root / clip["split"] / "frames" / clip["id"]
            try:
                paths = extract_frames(video, offsets, out_dir, max_side=768)
            except (subprocess.CalledProcessError, RuntimeError) as error:
                logger.warning("dropping %s: %s", clip["id"], error)
                continue
            frames = [
                {"time": frame["time"], "image": str(path.relative_to(root))}
                for frame, path in zip(clip["frames"], paths, strict=True)
            ]
            done.append({**clip, "frames": frames, "meta": {**clip.get("meta", {}), "frame_source": video_url}})
    volume.commit()
    return done


def sample_by_split(clips: list[dict], max_clips: int, seed: int) -> list[dict]:
    """A seeded sample of `max_clips` that keeps each split's share."""
    if not max_clips or len(clips) <= max_clips:
        return clips
    by_split: dict[str, list[dict]] = defaultdict(list)
    for clip in clips:
        by_split[clip["split"]].append(clip)
    rng = random.Random(seed)
    picked = []
    for _, group in sorted(by_split.items()):
        picked.extend(rng.sample(group, min(len(group), max(1, round(max_clips * len(group) / len(clips))))))
    return picked


@app.function(image=image, volumes={"/data": volume}, timeout=12 * 3600)
def collect_frames(plans: str, dataset: str, max_clips: int = 0, seed: int = 0, chunk: int = 40) -> dict:
    """Collect the frames of `/data/plans/<plans>.jsonl` into `/data/datasets/<dataset>`; returns counts only."""
    volume.reload()
    path = PLANS / f"{plans}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no plans at {path}: run `modal run porcheye/data/collect.py::plan --source {plans}`")
    lines = path.read_text(encoding="utf-8").splitlines()
    clips = sample_by_split([json.loads(line) for line in lines if line.strip()], max_clips, seed)
    from_video = [clip for clip in clips if "#t=" in clip["frames"][0]["image"]]
    from_images = [clip for clip in clips if "#t=" not in clip["frames"][0]["image"]]
    done = []
    if from_images:
        chunks = [from_images[index : index + chunk] for index in range(0, len(from_images), chunk)]
        done += [clip for batch in fetch_chunk.map([dataset] * len(chunks), chunks) for clip in batch]
    if from_video:
        by_video: dict[str, list[dict]] = defaultdict(list)
        for clip in from_video:
            by_video[clip["frames"][0]["image"].rsplit("#t=", 1)[0]].append(clip)
        videos = sorted(by_video)
        batches = extract_video.map([dataset] * len(videos), videos, [by_video[video] for video in videos])
        done += [clip for batch in batches for clip in batch]
    counts = write_splits((Clip.from_json(clip) for clip in done), DATA / "datasets" / dataset)
    volume.commit()
    return {"dataset": f"/data/datasets/{dataset}", "clips": counts, "dropped": len(clips) - len(done)}


@app.local_entrypoint()
def plan(source: str, seed: int = 0) -> None:
    if source not in SOURCES:
        raise SystemExit(f"--source must be one of {', '.join(SOURCES)}")
    sys.stdout.write(json.dumps(plan_source.remote(source, seed), indent=1) + "\n")


@app.local_entrypoint()
def collect(plans: str, dataset: str, max_clips: int = 0, seed: int = 0, chunk: int = 40) -> None:
    sys.stdout.write(json.dumps(collect_frames.remote(plans, dataset, max_clips, seed, chunk), indent=1) + "\n")
