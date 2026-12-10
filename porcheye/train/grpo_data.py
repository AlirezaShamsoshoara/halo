"""Offline GRPO groups: several replies of the SFT model to one training row, each scored with `rewards.row_reward`.

A group is one row of Halo's offline GRPO format: the row's prompt (its keyframes as `images`), the first reply of
each sample as a completion, and its reward. A sample that asks to zoom is carried through the zoom loop, and its
reward is that of the answer it reached minus the zoom cost, so the group teaches when zooming pays. The SFT model
rarely zooms on its own, so rows with a small labeled object also get `forced_zooms` completions that make the
demonstration's zoom request, each scored by the answer the model then gives.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from porcheye.eval.backends import Backend, Conversation
from porcheye.eval.run import run_conversations
from porcheye.find import FIND_KINDS, find_rows
from porcheye.records import prompt_rows, zoom_turns
from porcheye.rewards import row_reward
from porcheye.schema import Clip, format_clock
from porcheye.zoom import ZoomRequest, crop, demonstration_target, expand_box, request_text

CHUNK = 64  # rows whose frames are held in memory at once


def select_rows(
    clips: Mapping[str, Sequence[Clip]], weights: Mapping[str, float], total: int, question_share: float, seed: int
) -> list[tuple[dict[str, Any], Clip]]:
    """A seeded draw of `total` rows, split across sources by `weights`; a `question_share` of them ask a question."""
    rng = random.Random(seed)
    norm = sum(weights.values())
    picked = []
    for name in sorted(weights):
        pool = list(clips[name])
        for clip in rng.sample(pool, min(len(pool), round(total * weights[name] / norm))):
            rows = prompt_rows(clip, max_questions=2)
            row = rng.choice(rows[1:]) if len(rows) > 1 and rng.random() < question_share else rows[0]
            picked.append((row, clip))
    rng.shuffle(picked)
    return picked


def select_find_rows(clips: Sequence[Clip], total: int, seed: int) -> list[tuple[dict[str, Any], Clip]]:
    """A seeded draw of `total` find rows from clips that carry find questions."""
    rows = [(row, clip) for clip in clips for row in find_rows(clip)]
    return random.Random(seed).sample(rows, min(total, len(rows)))


def _zoom_target(row: dict[str, Any], clip: Clip) -> ZoomRequest | None:
    """Where a forced zoom looks: the asked-for target's largest box for a find row, else the demonstration's."""
    if row["answer_kind"] in FIND_KINDS:
        if row["answer_kind"] == "absent":
            return None
        value = json.loads(row["answer_value_json"])
        stamp, box = max(
            ((stamp, box) for stamp, boxes in value["frames"].items() for box in boxes),
            key=lambda item: (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]),
        )
        return ZoomRequest(stamp, expand_box(box))
    return demonstration_target(clip) if row["question"] is None else None


def _sources(clip: Clip) -> list[Image.Image] | None:
    frames = sorted(clip.frames, key=lambda frame: frame.time)
    return [Image.open(f.full).convert("RGB") for f in frames] if all(f.full for f in frames) else None


def _forced_zoom(
    row: dict[str, Any], clip: Clip, images: list[Image.Image], sources: list[Image.Image] | None
) -> Conversation | None:
    """The row's conversation after a forced zoom request and its crop, or None when the row has no target."""
    request = _zoom_target(row, clip)
    if request is None:
        return None
    frames = sorted(clip.frames, key=lambda frame: frame.time)
    index = [format_clock(frame.time) for frame in frames].index(request.time)
    turns, _ = zoom_turns(request, frames[index].image)
    cut = crop((sources or images)[index], request.box)
    return Conversation(row, clip, [dict(m) for m in row["messages"]] + turns, [*images, cut], sources=sources)


def sample_groups(
    backend: Backend,
    items: Sequence[tuple[dict[str, Any], Clip]],
    samples: int,
    seed: int,
    max_zooms: int,
    forced_zooms: int = 0,
    after_zoom_samples: int = 0,
    crop_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Groups of replies with their rewards, sampled `CHUNK` rows at a time.

    Each row gives a first-turn group: `samples` sampled first replies plus `forced_zooms` forced zoom requests,
    each scored by the answer it led to. With `after_zoom_samples`, a row with a zoom target also gives an
    after-zoom group: the prompt holds the forced zoom and its crop (written under `crop_dir`), the completions are
    answers to it.
    """
    groups = []
    for start in range(0, len(items), CHUNK):
        chunk = items[start : start + CHUNK]
        frames = [[Image.open(path).convert("RGB") for path in row["images"]] for row, _ in chunk]
        sources = [_sources(clip) for _, clip in chunk]
        replies: list[list[tuple[str, float, int]]] = [[] for _ in chunk]
        for k in range(samples):
            conversations = [
                Conversation(row, clip, [dict(m) for m in row["messages"]], list(images), sources=src)
                for (row, clip), images, src in zip(chunk, frames, sources, strict=True)
            ]
            run_conversations(backend, conversations, seed + 1000 * k, max_zooms)
            for out, conversation in zip(replies, conversations, strict=True):
                zooms = len(conversation.turns) - 1
                reward = row_reward(conversation.turns[-1].text, conversation.row, conversation.clip, zooms)
                out.append((conversation.turns[0].text, reward, zooms))
        for k in range(forced_zooms):
            forced = [
                (out, _forced_zoom(row, clip, images, src))
                for out, (row, clip), images, src in zip(replies, chunk, frames, sources, strict=True)
            ]
            forced = [(out, c) for out, c in forced if c is not None]
            run_conversations(backend, [c for _, c in forced], seed + 500 + 1000 * k, max_zooms - 1)
            for out, conversation in forced:
                zooms = 1 + len(conversation.turns) - 1
                reward = row_reward(conversation.turns[-1].text, conversation.row, conversation.clip, zooms)
                out.append((request_text(_zoom_target(conversation.row, conversation.clip)), reward, zooms))
        for (row, clip), out in zip(chunk, replies, strict=True):
            groups.append(
                {
                    "id": row["id"],
                    "source": clip.source,
                    "task": row["task"],
                    "prompt": row["messages"],
                    "images": list(row["images"]),
                    "completions": [[{"role": "assistant", "content": text}] for text, _, _ in out],
                    "rewards": [reward for _, reward, _ in out],
                    "zooms": [zooms for _, _, zooms in out],
                }
            )
        if after_zoom_samples and crop_dir is not None:
            groups += _after_zoom_groups(backend, chunk, frames, sources, after_zoom_samples, seed, crop_dir)
    return groups


def _after_zoom_groups(
    backend: Backend,
    chunk: Sequence[tuple[dict[str, Any], Clip]],
    frames: list[list[Image.Image]],
    sources: list[list[Image.Image] | None],
    samples: int,
    seed: int,
    crop_dir: Path,
) -> list[dict[str, Any]]:
    from porcheye.keyframes import to_jpeg  # noqa: PLC0415 - keeps this module free of the keyframe extractor

    answers: dict[int, list[tuple[str, float]]] = {}
    prompts: dict[int, Conversation] = {}
    for k in range(samples):
        for index, ((row, clip), images, src) in enumerate(zip(chunk, frames, sources, strict=True)):
            conversation = _forced_zoom(row, clip, images, src)
            if conversation is None:
                continue
            prompts.setdefault(index, conversation)
            answers.setdefault(index, [])
        open_ = {
            index: _forced_zoom(chunk[index][0], chunk[index][1], frames[index], sources[index]) for index in prompts
        }
        run_conversations(backend, list(open_.values()), seed + 700 + 1000 * k, 0)
        for index, conversation in open_.items():
            reward = row_reward(conversation.turns[-1].text, conversation.row, conversation.clip, 1)
            answers[index].append((conversation.turns[-1].text, reward))
    groups = []
    for index, conversation in prompts.items():
        row, clip = chunk[index]
        path = crop_dir / f"{row['id'].replace(':', '_')}-after.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(to_jpeg(conversation.images[-1], max_side=512, quality=90))
        groups.append(
            {
                "id": f"{row['id']}:after-zoom",
                "source": clip.source,
                "task": f"{row['task']}_after_zoom",
                "prompt": conversation.messages,
                "images": [*row["images"], str(path)],
                "completions": [[{"role": "assistant", "content": text}] for text, _ in answers[index]],
                "rewards": [reward for _, reward in answers[index]],
                "zooms": [1] * len(answers[index]),
            }
        )
    return groups


def group_stats(groups: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What the GRPO data teaches: how many groups carry a signal, and the reward and zoom levels per source."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    for group in groups:
        by_source.setdefault(group["source"], []).append(group)

    def summary(gs: Sequence[dict[str, Any]]) -> dict[str, float]:
        rewards = [r for g in gs for r in g["rewards"]]
        return {
            "groups": len(gs),
            "groups_with_signal": sum(len(set(g["rewards"])) > 1 for g in gs),
            "mean_reward": sum(rewards) / len(rewards),
            "zoom_rate": sum(z > 0 for g in gs for z in g["zooms"]) / len(rewards),
        }

    return {"all": summary(groups), **{name: summary(gs) for name, gs in sorted(by_source.items())}}
