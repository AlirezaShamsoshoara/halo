"""Offline GRPO groups: several replies of the SFT model to one training row, each scored with `rewards.row_reward`.

A group is one row of Halo's offline GRPO format: the row's prompt (its keyframes as `images`), the first reply of
each sample as a completion, and its reward. A sample that asks to zoom is carried through the zoom loop, and its
reward is that of the answer it reached minus the zoom cost, so the group teaches when zooming pays. The SFT model
rarely zooms on its own, so rows with a small labeled object also get `forced_zooms` completions that make the
demonstration's zoom request, each scored by the answer the model then gives.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image

from porcheye.eval.backends import Backend, Conversation
from porcheye.eval.run import run_conversations
from porcheye.records import prompt_rows, zoom_turns
from porcheye.rewards import row_reward
from porcheye.schema import Clip, format_clock
from porcheye.zoom import crop, demonstration_target, request_text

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


def _forced_zoom(row: dict[str, Any], clip: Clip, images: list[Image.Image]) -> Conversation | None:
    """The row's conversation after the demonstration's zoom request and its crop, or None with no target."""
    request = demonstration_target(clip) if row["question"] is None else None
    if request is None:
        return None
    frames = sorted(clip.frames, key=lambda frame: frame.time)
    index = [format_clock(frame.time) for frame in frames].index(request.time)
    turns, _ = zoom_turns(request, frames[index].image)
    conversation = Conversation(
        row, clip, [dict(m) for m in row["messages"]] + turns, [*images, crop(images[index], request.box)]
    )
    return conversation


def sample_groups(
    backend: Backend,
    items: Sequence[tuple[dict[str, Any], Clip]],
    samples: int,
    seed: int,
    max_zooms: int,
    forced_zooms: int = 0,
) -> list[dict[str, Any]]:
    """One group per row: `samples` first replies and their rewards, plus `forced_zooms` demonstration zooms on
    rows that have a zoom target, sampled `CHUNK` rows at a time."""
    groups = []
    for start in range(0, len(items), CHUNK):
        chunk = items[start : start + CHUNK]
        frames = [[Image.open(path).convert("RGB") for path in row["images"]] for row, _ in chunk]
        replies: list[list[tuple[str, float, int]]] = [[] for _ in chunk]
        for k in range(samples):
            conversations = [
                Conversation(row, clip, [dict(m) for m in row["messages"]], list(images))
                for (row, clip), images in zip(chunk, frames, strict=True)
            ]
            run_conversations(backend, conversations, seed + 1000 * k, max_zooms)
            for out, conversation in zip(replies, conversations, strict=True):
                zooms = len(conversation.turns) - 1
                reward = row_reward(conversation.turns[-1].text, conversation.row, conversation.clip, zooms)
                out.append((conversation.turns[0].text, reward, zooms))
        for k in range(forced_zooms):
            forced = [
                (out, _forced_zoom(row, clip, images))
                for out, (row, clip), images in zip(replies, chunk, frames, strict=True)
            ]
            forced = [(out, c) for out, c in forced if c is not None]
            run_conversations(backend, [c for _, c in forced], seed + 500 + 1000 * k, max_zooms - 1)
            for out, conversation in forced:
                zooms = 1 + len(conversation.turns) - 1
                reward = row_reward(conversation.turns[-1].text, conversation.row, conversation.clip, zooms)
                out.append((request_text(demonstration_target(conversation.clip)), reward, zooms))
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
