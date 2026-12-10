"""The find-and-show dataset on Modal: overview frames, full-resolution zoom sources and find questions.

    modal run porcheye/data/find_set.py::build
    modal run porcheye/data/find_set.py::push --eval-repo <user>/porcheye-find --sft-repo <user>/porcheye-find-sft

Train clips come from each source's train split; val and test are the main eval set's clips, so the find test set
shares its cameras with nothing in training. Camera-trap zoom sources are the LILA originals; synthetic and MEVA
clips zoom into the 768 px frames the main task sees, from a 384 px overview.
"""

from __future__ import annotations

import io
import json
import random
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import modal

from porcheye.dataset import load_clips, write_splits
from porcheye.find import OVERVIEW_SIDE, demonstration, find_questions, find_rows
from porcheye.keyframes import to_jpeg
from porcheye.schema import Clip, format_clock
from porcheye.zoom import result_caption

DATA = Path("/data")
OUT = DATA / "datasets" / "porcheye-find"
SOURCES = {"cct": "porcheye-cct", "meva": "porcheye-meva", "synthetic": ("porcheye-synth-v1a", "porcheye-synth-v1b")}
TRAIN_CLIPS = {"cct": 1100, "synthetic": 1000, "meva": 133}
EVAL_PER_SOURCE = {"val": 120, "test": 150}
FULL_SIDE = 1600

app = modal.App("porcheye-find")
volume = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pillow", "numpy", "huggingface_hub", "datasets>=3")
    .add_local_python_source("porcheye")
)
SECRETS = [modal.Secret.from_name("huggingface")]


def _download(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError("unreachable")


def _materialize(clip: Clip, split: str, sources: list[str | None]) -> Clip:
    """Write the clip's overview frames and zoom sources under OUT; `sources[i]` is an original's URL or None."""
    from PIL import Image  # noqa: PLC0415 - container-only

    frames = []
    for index, (frame, url) in enumerate(zip(sorted(clip.frames, key=lambda f: f.time), sources, strict=True)):
        stem = f"{split}/frames/{clip.id}/{index:03d}"
        (OUT / stem).parent.mkdir(parents=True, exist_ok=True)
        with Image.open(frame.image) as shown:
            (OUT / f"{stem}.jpg").write_bytes(to_jpeg(shown, max_side=OVERVIEW_SIDE, quality=88))
            full = Image.open(io.BytesIO(_download(url))) if url else shown.copy()
        (OUT / f"{stem}.full.jpg").write_bytes(to_jpeg(full, max_side=FULL_SIDE, quality=90))
        frames.append(replace(frame, image=f"{stem}.jpg", full=f"{stem}.full.jpg"))
    return replace(clip, frames=frames, split=split)


def _with_questions(clip: Clip, seed: int) -> Clip | None:
    questions = find_questions(clip, random.Random(f"find:{seed}:{clip.id}"))
    return replace(clip, questions=questions) if questions else None


@app.function(image=image, volumes={"/data": volume}, secrets=SECRETS, cpu=8, memory=16384, timeout=6 * 3600)
def build_set(eval_dataset: str, seed: int = 0) -> dict:
    from porcheye.eval.run import per_source_sample  # noqa: PLC0415

    volume.reload()
    shutil.rmtree(OUT, ignore_errors=True)
    rng = random.Random(seed)
    jobs: list[tuple[Clip, str]] = []
    for source, names in SOURCES.items():
        pool = [
            c
            for name in ([names] if isinstance(names, str) else names)
            for c in load_clips(str(DATA / "datasets" / name), "train")
        ]
        pool = [c for c in (_with_questions(c, seed) for c in pool) if c is not None]
        jobs += [(c, "train") for c in rng.sample(pool, min(TRAIN_CLIPS[source], len(pool)))]
    for split, count in EVAL_PER_SOURCE.items():
        pool = [c for c in (_with_questions(c, seed) for c in load_clips(eval_dataset, split)) if c is not None]
        jobs += [(c, split) for c in per_source_sample(pool, count)]

    def originals(clip: Clip) -> list[str | None]:
        urls = clip.meta.get("frame_sources") if clip.source == "cct" else None
        return list(urls) if urls and len(urls) == len(clip.frames) else [None] * len(clip.frames)

    with ThreadPoolExecutor(max_workers=24) as pool:
        built = list(pool.map(lambda job: _materialize(job[0], job[1], originals(job[0])), jobs))
    counts = write_splits(built, OUT)
    volume.commit()
    questions = {}
    for clip in built:
        for q in clip.questions:
            key = f"{clip.split}/{clip.source}/{q.kind}"
            questions[key] = questions.get(key, 0) + 1
    return {"clips": counts, "questions": dict(sorted(questions.items()))}


def _sft_records(clips: list[Clip], crop_dir: Path) -> list[dict]:
    """Find demonstrations: the request, an optional zoom with its crop, then the answer; images as file paths."""
    from PIL import Image  # noqa: PLC0415

    from porcheye.zoom import ZoomRequest, crop  # noqa: PLC0415

    records = []
    for clip in clips:
        frames = sorted(clip.frames, key=lambda f: f.time)
        stamps = [format_clock(f.time) for f in frames]
        for row, question in zip(find_rows(clip), clip.questions, strict=True):
            zoom, reply = demonstration(clip, question)
            messages = list(row["messages"])
            images = list(row["images"])
            if zoom is not None:
                frame = frames[stamps.index(zoom["time"])]
                out = crop_dir / f"{row['id'].replace(':', '_')}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(frame.full or frame.image) as full:
                    out.write_bytes(to_jpeg(crop(full, tuple(zoom["box"])), max_side=512, quality=90))
                request = ZoomRequest(zoom["time"], tuple(zoom["box"]))
                messages += [
                    {"role": "assistant", "content": json.dumps(zoom)},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": result_caption(request)}, {"type": "image"}],
                    },
                ]
                images.append(str(out))
            messages.append({"role": "assistant", "content": json.dumps(reply)})
            records.append(
                {
                    "id": row["id"],
                    "clip_id": clip.id,
                    "source": clip.source,
                    "task": row["task"],
                    "zooms": int(zoom is not None),
                    "messages": json.dumps(messages, ensure_ascii=False),
                    "images": images,
                }
            )
    return records


@app.function(
    image=image, volumes={"/data": volume}, secrets=SECRETS, cpu=8, memory=32768, timeout=6 * 3600, nonpreemptible=True
)
def push_sets(eval_repo: str, sft_repo: str, main_sft_repo: str, replay_rows: int, seed: int = 0) -> dict:
    """Push the find eval set (val, test: frames, zoom sources, clips.jsonl) and the find SFT mix: every find
    demonstration of the train clips plus `replay_rows` rows of the main SFT set, so the event log is not forgotten."""
    from datasets import Dataset, DatasetDict, Features, Sequence, Value, concatenate_datasets, load_dataset  # noqa: PLC0415
    from datasets import Image as HfImage  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    volume.reload()
    api = HfApi()
    staging = DATA / "staging" / eval_repo.replace("/", "__")
    shutil.rmtree(staging, ignore_errors=True)
    for split in ("val", "test"):
        (staging / split).mkdir(parents=True)
        shutil.copytree(OUT / split / "frames", staging / split / "frames")
        shutil.copyfile(OUT / split / "clips.jsonl", staging / split / "clips.jsonl")
    (staging / "README.md").write_text(
        "# PorchEye find-and-show eval set\n\nMade for the White Circle Halo Competition. Each clip carries find questions "
        "(locate, identify, absent) with the true boxes per keyframe; `*.jpg` frames are the 384 px overview the model sees "
        "and `*.full.jpg` the full-resolution copies zoom crops come from. Sources and licenses as in porcheye-eval.\n"
    )
    api.create_repo(eval_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=eval_repo, repo_type="dataset", folder_path=str(staging), commit_message="Find eval set")

    train = load_clips(str(OUT), "train")
    val = load_clips(str(OUT), "val")
    crops = DATA / "crops" / sft_repo.replace("/", "__")
    features = Features(
        {
            "id": Value("string"),
            "clip_id": Value("string"),
            "source": Value("string"),
            "task": Value("string"),
            "zooms": Value("int32"),
            "messages": Value("string"),
            "images": Sequence(HfImage()),
        }
    )
    main = load_dataset(main_sft_repo)
    replay = main["train"].shuffle(seed=seed).select(range(min(replay_rows, len(main["train"])))).cast(features)
    find_train = Dataset.from_list(_sft_records(train, crops), features=features)
    find_val = Dataset.from_list(_sft_records(val, crops), features=features)
    mixed = DatasetDict(
        {
            "train": concatenate_datasets([find_train, replay]).shuffle(seed=seed),
            "validation": concatenate_datasets([find_val, main["validation"].cast(features).select(range(200))]),
        }
    )
    mixed.push_to_hub(sft_repo, private=True, max_shard_size="500MB")
    return {
        "find_train_rows": len(find_train),
        "replay_rows": len(replay),
        "find_zoom_demos": sum(find_train["zooms"]),
        "validation_rows": len(mixed["validation"]),
    }


SFT_LOCAL = DATA / "datasets" / "porcheye-find-sft"


def _save_local(rows: dict[str, list[dict]]) -> None:
    """Save the splits with `save_to_disk`, the local layout Halo loads; images stay file paths, not embedded."""
    from datasets import Dataset, DatasetDict  # noqa: PLC0415 - container-only

    shutil.rmtree(SFT_LOCAL, ignore_errors=True)
    DatasetDict({split: Dataset.from_list(records) for split, records in rows.items()}).save_to_disk(str(SFT_LOCAL))
    volume.commit()


@app.function(image=image, volumes={"/data": volume}, cpu=8, memory=32768, timeout=3 * 3600)
def write_sft_local(replay_rows: int, seed: int = 0) -> dict:
    """The find SFT mix as local JSONL on the data volume, images as file paths, which Halo reads in place: every
    find demonstration of the train clips plus `replay_rows` event-log and question rows of the main mix, so the
    event log is not forgotten. Pushing the same rows to the Hub embeds every image and takes hours."""
    from porcheye.data.mix import mix_train, per_turn_rows, sft_records  # noqa: PLC0415

    volume.reload()
    crops = DATA / "crops" / "porcheye-find-sft"
    train = load_clips(str(OUT), "train")
    val = load_clips(str(OUT), "val")
    sources = {
        source: [
            c
            for name in ([names] if isinstance(names, str) else names)
            for c in load_clips(str(DATA / "datasets" / name), "train")
        ]
        for source, names in SOURCES.items()
    }
    replay_clips = mix_train(sources, {"cct": 900, "meva": 133, "synthetic": 1400}, 2433, seed)
    replay = sft_records(replay_clips, crops / "replay")
    random.Random(seed).shuffle(replay)
    rows = {
        "train": per_turn_rows(_sft_records(train, crops) + replay[:replay_rows]),
        "validation": per_turn_rows(_sft_records(val, crops)),
    }
    random.Random(seed).shuffle(rows["train"])
    _save_local(rows)
    return {split: len(records) for split, records in rows.items()} | {
        "zoom_turn_rows": sum(":turn" in r["id"] for r in rows["train"]),
        "replay_rows": min(replay_rows, len(replay)),
    }


@app.local_entrypoint()
def sft_local(replay_rows: int = 2500) -> None:
    sys.stdout.write(json.dumps(write_sft_local.remote(replay_rows), indent=1) + "\n")


@app.function(
    image=image, volumes={"/data": volume}, secrets=SECRETS, cpu=8, memory=16384, timeout=6 * 3600, nonpreemptible=True
)
def publish_raw(find_repo: str, sft_repo: str) -> dict:
    """Upload the find set (every split, overview frames and zoom sources) and the find SFT mix as plain files: the
    mix as JSONL whose image paths are relative to the repo, next to a copy of every image it names. Embedding the
    images in parquet instead takes hours."""
    from datasets import load_from_disk  # noqa: PLC0415 - container-only
    from huggingface_hub import HfApi  # noqa: PLC0415

    volume.reload()
    api = HfApi()
    (OUT / "README.md").write_text(
        "# PorchEye find-and-show set\n\nMade for the White Circle Halo Competition. Each clip carries find questions "
        "(locate, identify, absent) with the true boxes per keyframe. `*.jpg` frames are the 384 px overview the model "
        "sees and `*.full.jpg` the full-resolution copies zoom crops come from. Train clips come from the train splits "
        "of porcheye-sft's sources; val and test are clips of porcheye-eval. Sources and licenses as in porcheye-eval.\n"
    )
    api.create_repo(find_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=find_repo, repo_type="dataset", folder_path=str(OUT), commit_message="Find set")

    staging = DATA / "staging" / sft_repo.replace("/", "__")
    shutil.rmtree(staging, ignore_errors=True)
    mix = load_from_disk(str(SFT_LOCAL))
    counts = {}
    for split in mix:
        rows = []
        for row in mix[split]:
            images = []
            for path in row["images"]:
                relative = Path("images") / Path(path).relative_to(DATA)
                target = staging / relative
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                images.append(str(relative))
            rows.append(row | {"images": images})
        (staging / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        counts[split] = len(rows)
    (staging / "README.md").write_text(
        "# PorchEye find SFT mix\n\nMade for the White Circle Halo Competition: the rows of the second training stage. "
        "Find-and-show demonstrations (a zoom on targets under 4% of the frame, then the answer), split into one row per "
        "assistant turn, plus 2,500 event-log rows replayed from porcheye-sft. `messages` is JSON text; `images` are paths "
        "into `images/`, one per image placeholder in order.\n"
    )
    api.create_repo(sft_repo, repo_type="dataset", private=True, exist_ok=True)
    stale = [f for f in api.list_repo_files(sft_repo, repo_type="dataset") if f.startswith("data/")]
    if stale:  # parquet shards of an interrupted embedded push
        api.delete_files(sft_repo, stale, repo_type="dataset", commit_message="Drop an interrupted parquet push")
    api.upload_folder(repo_id=sft_repo, repo_type="dataset", folder_path=str(staging), commit_message="Find SFT mix")
    return counts


@app.local_entrypoint()
def publish(
    find_repo: str = "Crashbandicoote2/porcheye-find", sft_repo: str = "Crashbandicoote2/porcheye-find-sft"
) -> None:
    sys.stdout.write(json.dumps(publish_raw.remote(find_repo, sft_repo), indent=1) + "\n")


@app.local_entrypoint()
def build(eval_dataset: str = "Crashbandicoote2/porcheye-eval", seed: int = 0) -> None:
    sys.stdout.write(json.dumps(build_set.remote(eval_dataset, seed), indent=1) + "\n")


@app.local_entrypoint()
def push(
    eval_repo: str, sft_repo: str, main_sft_repo: str = "Crashbandicoote2/porcheye-sft", replay_rows: int = 2500
) -> None:
    sys.stdout.write(json.dumps(push_sets.remote(eval_repo, sft_repo, main_sft_repo, replay_rows), indent=1) + "\n")
