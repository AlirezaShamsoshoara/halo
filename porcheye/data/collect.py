"""Download the frames of clip plans on Modal and write a PorchEye dataset to the Modal Volume.

    modal run porcheye/data/collect.py --plans .cache/cct/cct_plans_all.jsonl --dataset cct-v1 --max-clips 2500

Plans are clips whose frames are image URLs (`cameratraps.py`) or `<video URL>#t=<seconds>` (`meva.py`).
Each frame is downloaded or extracted with ffmpeg, downscaled to 768 px and stored as
`<split>/frames/<clip id>/<index>.jpg` under `/data/datasets/<dataset>`. A clip with a frame that
fails is dropped, not half-written.
"""

from __future__ import annotations

import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

import modal

DATA = Path("/data")
logger = logging.getLogger(__name__)

app = modal.App("porcheye-collect")
volume = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("pillow", "numpy", "scipy")
    .add_local_python_source("porcheye")
)


def _download(url: str, attempts: int = 3) -> bytes:
    import time  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


@app.function(image=image, volumes={"/data": volume}, timeout=3600, max_containers=32, retries=1)
def fetch_chunk(dataset: str, clips: list[dict]) -> list[dict]:
    import io  # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415

    from porcheye.keyframes import to_jpeg  # noqa: PLC0415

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


@app.function(
    image=image, volumes={"/data": volume}, timeout=3600, max_containers=16, retries=1, ephemeral_disk=50 * 1024
)
def extract_video(dataset: str, video_url: str, clips: list[dict]) -> list[dict]:
    """Download one video once and pull every planned frame of its clips out of it."""
    import subprocess  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    from porcheye.data.meva import FPS  # noqa: PLC0415
    from porcheye.keyframes import extract_frames  # noqa: PLC0415

    root = DATA / "datasets" / dataset
    done = []
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / Path(video_url).name
        try:
            urllib.request.urlretrieve(video_url, video)
        except OSError as error:
            logger.warning("dropping %d clips of %s: %s", len(clips), video_url, error)
            return []
        rate = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "csv=p=0",
                str(video),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        numerator, _, denominator = rate.partition("/")
        if abs(float(numerator) / float(denominator or 1) - FPS) > 0.5:
            raise RuntimeError(f"{video_url} runs at {rate} fps; the plans assume {FPS}")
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


@app.function(image=image, volumes={"/data": volume}, timeout=600)
def write_index(dataset: str, clips: list[dict]) -> dict[str, int]:
    from porcheye.dataset import write_splits  # noqa: PLC0415
    from porcheye.schema import Clip  # noqa: PLC0415

    counts = write_splits((Clip.from_json(clip) for clip in clips), DATA / "datasets" / dataset)
    volume.commit()
    return counts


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


@app.local_entrypoint()
def main(plans: str, dataset: str, max_clips: int = 0, seed: int = 0, chunk: int = 40) -> None:
    clips = [json.loads(line) for line in Path(plans).read_text().splitlines() if line.strip()]
    clips = sample_by_split(clips, max_clips, seed)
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
        done += [
            clip
            for batch in extract_video.map([dataset] * len(videos), videos, [by_video[v] for v in videos])
            for clip in batch
        ]
    counts = write_index.remote(dataset, done)
    sys.stdout.write(
        json.dumps(
            {"dataset": f"/data/datasets/{dataset}", "clips": counts, "dropped": len(clips) - len(done)}, indent=1
        )
        + "\n"
    )
