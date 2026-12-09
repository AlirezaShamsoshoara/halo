"""Build clip plans from public annotations and collect their frames, all on Modal, into the `porcheye-data` Volume.

    modal run porcheye/data/collect.py::plan --source cct
    modal run porcheye/data/collect.py::collect --plans cct --dataset cct-v1 --max-clips 3000

`plan` reads a source's public annotations and writes `/data/plans/<source>.jsonl`: clips whose frames are
image URLs (Caltech Camera Traps) or `<video URL>#t=<seconds>` (MEVA). `collect` downloads or extracts each
frame, downscales it to 768 px and writes `<split>/frames/<clip id>/<index>.jpg` and the split indexes under
`/data/datasets/<dataset>`; for video clips a person detector then retimes arrivals and departures. A clip with a frame that fails is dropped, not half-written. The machine that runs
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

from porcheye import tracking
from porcheye.data.cameratraps import BOXES_URL, METADATA_URL, SPLITS_URL, build_plans
from porcheye.data.meva import ANNOTATION_ROOTS, FPS, plan_paths, unique_videos
from porcheye.data.people import PersonDetector
from porcheye.dataset import load_clips, write_splits
from porcheye.keyframes import extract_frames, to_jpeg
from porcheye.schema import Clip

DATA = Path("/data")
PLANS = DATA / "plans"
SOURCES = ("cct", "meva")
MEVA_REPO = "https://gitlab.kitware.com/meva/meva-data-repo.git"
logger = logging.getLogger(__name__)

app = modal.App("porcheye-collect")
volume = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name(
    "porcheye-hf", create_if_missing=True, version=2
)  # never reloaded: open cache logs block a reload
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install("pillow", "numpy", "scipy", "pyyaml", "wandb")
    .add_local_python_source("porcheye")
)
detector_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers>=4.50", "pillow", "numpy", "scipy", "pyyaml", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf"})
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
            metadata, splits, boxes = (
                Path(tmp) / "metadata.json.zip",
                Path(tmp) / "splits.json",
                Path(tmp) / "boxes.json",
            )
            for path, url in ((metadata, METADATA_URL), (splits, SPLITS_URL), (boxes, BOXES_URL)):
                path.write_bytes(_download(url))
            return build_plans(metadata, splits, boxes, seed)
    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp) / "meva"
        git = ["git", "-C", str(checkout)]
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", MEVA_REPO, str(checkout)],
            check=True,
        )
        subprocess.run([*git, "sparse-checkout", "set", *ANNOTATION_ROOTS], check=True)
        subprocess.run([*git, "checkout"], check=True)
        paths = [
            str(path.relative_to(checkout))
            for root in ANNOTATION_ROOTS
            for path in (checkout / root).rglob("*.activities.yml")
        ]
        return plan_paths(unique_videos(paths), lambda path: (checkout / path).read_text(encoding="utf-8"), seed)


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
                frames.append({"time": frame["time"], "image": relative, "objects": frame.get("objects", [])})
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
        probe = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
        ]
        found = subprocess.run([*probe, "-of", "json", str(video)], check=True, capture_output=True, text=True)
        stream = json.loads(found.stdout)["streams"][0]
        numerator, _, denominator = stream["r_frame_rate"].partition("/")
        if abs(float(numerator) / float(denominator or 1) - FPS) > 0.5:
            raise RuntimeError(f"{video_url} runs at {stream['r_frame_rate']} fps; the plans assume {FPS}")
        width, height = int(stream["width"]), int(stream["height"])
        for clip in clips:
            offsets = [float(frame["image"].rsplit("#t=", 1)[1]) for frame in clip["frames"]]
            out_dir = root / clip["split"] / "frames" / clip["id"]
            try:
                paths = extract_frames(video, offsets, out_dir, max_side=768)
            except (subprocess.CalledProcessError, RuntimeError) as error:
                logger.warning("dropping %s: %s", clip["id"], error)
                continue
            frames = [
                {
                    "time": frame["time"],
                    "image": str(path.relative_to(root)),
                    "objects": [normalize_object(obj, width, height) for obj in frame.get("objects", [])],
                }
                for frame, path in zip(clip["frames"], paths, strict=True)
            ]
            done.append({**clip, "frames": frames, "meta": {**clip.get("meta", {}), "frame_source": video_url}})
    volume.commit()
    return done


def normalize_object(obj: dict, width: int, height: int) -> dict:
    """An object with a pixel box (`box_px`) given its 0-1000 box instead; one already normalized is kept."""
    if "box_px" not in obj:
        return obj
    x0, y0, x1, y1 = obj["box_px"]
    box = [round(1000 * x0 / width), round(1000 * y0 / height), round(1000 * x1 / width), round(1000 * y1 / height)]
    return {key: value for key, value in obj.items() if key != "box_px"} | {"box": box}


@app.cls(image=detector_image, gpu="L4", volumes={"/data": volume, "/hf": hf_cache}, timeout=3600, max_containers=4)
class PeopleDetector:
    """Retimes video clips' arrivals and departures from the people a detector sees in each keyframe."""

    @modal.enter()
    def load(self) -> None:
        self.detector = PersonDetector("cuda")

    @modal.method()
    def relabel(self, dataset: str, clips: list[dict]) -> list[dict]:
        volume.reload()
        root = DATA / "datasets" / dataset
        out = []
        for raw in clips:
            clip = Clip.from_json(raw)
            frames = sorted(clip.frames, key=lambda frame: frame.time)
            relabeled = self.detector.relabel(
                clip, [Image.open(root / frame.image).convert("RGB") for frame in frames]
            )
            if relabeled is not None:
                out.append(relabeled.to_json())
        return out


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


@app.function(image=image, volumes={"/data": volume}, secrets=[modal.Secret.from_name("wandb")], timeout=12 * 3600)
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
        extracted = [clip for batch in batches for clip in batch]
        chunks = [extracted[index : index + chunk] for index in range(0, len(extracted), chunk)]
        relabeled = [clip for batch in PeopleDetector().relabel.map([dataset] * len(chunks), chunks) for clip in batch]
        logger.warning("person detector kept %d of %d video clips", len(relabeled), len(extracted))
        done += relabeled
    final = [Clip.from_json(clip) for clip in done]
    counts = write_splits(final, DATA / "datasets" / dataset)
    volume.commit()
    summary = {"dataset": f"/data/datasets/{dataset}", "clips": counts, "dropped": len(clips) - len(done)}
    volume.reload()  # frames were written and committed by other containers
    tracking.log_dataset("data-collect", dataset, summary, final, DATA / "datasets" / dataset)
    return summary


@app.function(image=image, volumes={"/data": volume}, secrets=[modal.Secret.from_name("wandb")], timeout=3600)
def log_collected(dataset: str) -> dict:
    """Log a dataset collected before W&B logging existed, as `collect_frames` logs a new one."""
    volume.reload()
    root = DATA / "datasets" / dataset
    splits = [split for split in ("train", "val", "test") if (root / split / "clips.jsonl").exists()]
    clips = [clip for split in splits for clip in load_clips(str(root), split)]
    summary = {"dataset": str(root), "clips": dict(Counter(clip.split for clip in clips))}
    tracking.log_dataset("data-collect", dataset, summary, clips, root)
    return summary


@app.local_entrypoint()
def log(dataset: str) -> None:
    sys.stdout.write(json.dumps(log_collected.remote(dataset), indent=1) + "\n")


@app.local_entrypoint()
def plan(source: str, seed: int = 0) -> None:
    if source not in SOURCES:
        raise SystemExit(f"--source must be one of {', '.join(SOURCES)}")
    sys.stdout.write(json.dumps(plan_source.remote(source, seed), indent=1) + "\n")


@app.local_entrypoint()
def collect(plans: str, dataset: str, max_clips: int = 0, seed: int = 0, chunk: int = 40) -> None:
    sys.stdout.write(json.dumps(collect_frames.remote(plans, dataset, max_clips, seed, chunk), indent=1) + "\n")
