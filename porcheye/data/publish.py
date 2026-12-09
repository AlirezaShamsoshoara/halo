"""Build the training set and the eval set from datasets on the Modal Volume, and push both to the Hub.

    modal run porcheye/data/publish.py --sources synth-v1,cct-v1,meva-v1 --weights 0.55,0.3,0.15 \
        --train-clips 8000 --sft-repo <user>/porcheye-sft --eval-repo <user>/porcheye-eval

Both repos are created private; you switch them to public for the final submission. The SFT repo
holds parquet rows (`messages` JSON text, `images`) with train and validation splits; the eval repo
holds `val/` and `test/` as `clips.jsonl` plus JPEG frames, which `porcheye.eval.run` reads.
"""

from __future__ import annotations

import dataclasses
import json
import random
import shutil
import sys
from pathlib import Path

import modal

from porcheye.data.overlap import OVERLAP_REPORT

DATA = Path("/data")
LICENSES = {
    "synthetic": "generated for this project with Qwen/Qwen-Image and Qwen/Qwen-Image-Edit (Apache-2.0)",
    "cct": "Caltech Camera Traps via LILA BC, Community Data License Agreement (permissive variant)",
    "meva": "MEVA (Kitware/IARPA), CC BY 4.0",
}

app = modal.App("porcheye-publish")
volume = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets>=3", "huggingface_hub[hf_transfer]", "pillow", "numpy", "scipy")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("porcheye")
)


def _card(kind: str, counts: dict, clip_sources: set[str]) -> str:
    used = [LICENSES[name] for name in sorted(clip_sources)]
    lines = [
        "---",
        "license: other",
        "task_categories:",
        "- image-text-to-text",
        "tags:",
        "- halo-competition",
        "- security-camera",
        "---",
        "",
        f"# PorchEye {kind}",
        "",
        "Made for the White Circle Halo Competition. Timestamped home-camera keyframes paired with a JSON event log "
        "(people arriving and leaving, packages, mail, vehicles, animals), used to post-train a vision-language model with Halo.",
        "",
        f"Rows: {json.dumps(counts)}",
        "",
        "## Sources and licenses",
        "",
        *(f"- {line}" for line in used),
        "",
        "Each source keeps its own license; credit them when you reuse the data. Ground truth comes from each source's "
        "annotations or, for synthetic clips, from the scenario that generated them, never from a model.",
    ]
    return "\n".join(lines) + "\n"


def capped(clips: list, cap: int, seed: int) -> list:
    """At most `cap` clips (all when `cap` is 0), drawn so that clips with and without events keep their shares."""
    if not cap or len(clips) <= cap:
        return list(clips)
    rng = random.Random(seed)
    empty = [clip for clip in clips if not clip.events]
    busy = [clip for clip in clips if clip.events]
    keep_empty = round(cap * len(empty) / len(clips))
    return sorted(rng.sample(empty, keep_empty) + rng.sample(busy, cap - keep_empty), key=lambda clip: clip.id)


@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=6 * 3600,
    cpu=8,
    memory=32768,
    nonpreemptible=True,  # a preempted push restarts from the top, which cost a full hour once
)
def build_and_push(
    sources: list[str],
    weights: list[float],
    train_clips: int,
    sft_repo: str,
    eval_repo: str,
    seed: int = 0,
    eval_cap: int = 300,
    val_cap: int = 100,
) -> dict:
    """Push the SFT mix and the eval set. Each source gives the eval set at most `eval_cap` test clips and
    `val_cap` val clips, a seeded draw that keeps its share of empty clips."""
    from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    from porcheye.data.mix import mix_train, sft_records  # noqa: PLC0415
    from porcheye.dataset import load_clips, write_splits  # noqa: PLC0415
    from porcheye.schema import Clip  # noqa: PLC0415

    volume.reload()
    loaded = {
        split: {
            name: load_clips(str(DATA / "datasets" / name), split)
            for name in sources
            if (DATA / "datasets" / name / split).exists()
        }
        for split in ("train", "val", "test")
    }
    train = mix_train(loaded["train"], dict(zip(sources, weights, strict=True)), train_clips, seed)
    val = [clip for clips in loaded["val"].values() for clip in capped(clips, val_cap, seed)]
    flagged = set()
    if OVERLAP_REPORT.exists():  # test clips with a keyframe that nearly duplicates a training keyframe
        flagged = {
            clip_id for r in json.loads(OVERLAP_REPORT.read_text()).values() for clip_id in r["flagged_test_clips"]
        }
    test = [
        clip
        for clips in loaded["test"].values()
        for clip in capped([c for c in clips if c.id not in flagged], eval_cap, seed)
    ]

    crops = DATA / "crops" / sft_repo.replace("/", "__")
    features = Features(
        {
            "id": Value("string"),
            "clip_id": Value("string"),
            "source": Value("string"),
            "task": Value("string"),
            "zooms": Value("int32"),
            "messages": Value("string"),
            "images": Sequence(Image()),
        }
    )
    splits = DatasetDict(
        {
            "train": Dataset.from_list(sft_records(train, crops), features=features),
            "validation": Dataset.from_list(sft_records(val, crops), features=features),
        }
    )
    splits.push_to_hub(sft_repo, private=True, max_shard_size="500MB")
    api = HfApi()
    counts = {name: len(split) for name, split in splits.items()}
    clip_sources = {clip.source for clip in (*train, *val, *test)}
    api.upload_file(
        path_or_fileobj=_card("SFT data", counts, clip_sources).encode(),
        path_in_repo="README.md",
        repo_id=sft_repo,
        repo_type="dataset",
    )

    staging = DATA / "staging" / eval_repo.replace("/", "__")
    shutil.rmtree(staging, ignore_errors=True)
    for split_name, clips in (("val", val), ("test", test)):
        relocated = []
        for clip in clips:
            frames = []
            for index, frame in enumerate(clip.frames):
                relative = f"{split_name}/frames/{clip.id}/{index:03d}.jpg"
                (staging / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(frame.image, staging / relative)
                frames.append(dataclasses.replace(frame, image=relative))
            relocated.append(
                Clip(clip.id, clip.source, clip.camera, split_name, frames, clip.events, clip.questions, clip.meta)
            )
        write_splits(relocated, staging)
    eval_counts = {"val": len(val), "test": len(test)}
    (staging / "README.md").write_text(_card("eval set", eval_counts, clip_sources))
    api.create_repo(eval_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=eval_repo, repo_type="dataset", folder_path=str(staging), commit_message="Eval set")
    return {
        "sft": counts,
        "eval": eval_counts,
        "train_by_source": {name: sum(c.source == name for c in train) for name in {c.source for c in train}},
    }


@app.local_entrypoint()
def main(
    sources: str,
    weights: str,
    train_clips: int,
    sft_repo: str,
    eval_repo: str,
    seed: int = 0,
    eval_cap: int = 300,
    val_cap: int = 100,
) -> None:
    names = [name.strip() for name in sources.split(",")]
    shares = [float(value) for value in weights.split(",")]
    result = build_and_push.remote(names, shares, train_clips, sft_repo, eval_repo, seed, eval_cap, val_cap)
    sys.stdout.write(json.dumps(result, indent=1) + "\n")
