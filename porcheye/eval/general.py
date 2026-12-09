"""The general check: does training on porch clips cost the model its general skills?

A seeded draw of multiple-choice items from MMStar (images) and MMLU-Pro (text), answered with one letter and
scored by exact match. Run it on the base and the trained model with the same draw.
"""

from __future__ import annotations

import random
import re
from typing import Any

from porcheye.eval.backends import Conversation, VLLMBackend
from porcheye.schema import Clip

_LETTER = re.compile(r"\b([A-J])\b")
SOURCES = {"mmstar": ("Lin-Chen/MMStar", "val"), "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "test")}


def _items(name: str, count: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset  # noqa: PLC0415 - only the general check reads Hub datasets

    repo, split = SOURCES[name]
    rows = load_dataset(repo, split=split)
    picked = random.Random(seed).sample(range(len(rows)), min(count, len(rows)))
    items = []
    for index in picked:
        row = rows[index]
        if name == "mmstar":
            items.append({"question": row["question"], "answer": row["answer"].strip(), "image": row["image"]})
        else:
            letters = "ABCDEFGHIJ"
            options = "\n".join(f"{letters[i]}. {text}" for i, text in enumerate(row["options"]))
            items.append({"question": f"{row['question']}\n{options}", "answer": row["answer"].strip(), "image": None})
    return items


def first_letter(text: str) -> str | None:
    found = _LETTER.search(text.strip().upper())
    return found.group(1) if found else None


def run_general(backend: VLLMBackend, count: int = 300, seed: int = 0) -> dict[str, Any]:
    """Accuracy per source on `count` items each; replies are greedy and capped at a few tokens."""
    report: dict[str, Any] = {}
    empty = Clip("general", "general", "general", "test", [], [])
    for name in SOURCES:
        items = _items(name, count, seed)
        conversations = []
        for item in items:
            parts: list[dict[str, Any]] = [{"type": "image"}] if item["image"] is not None else []
            parts.append({"type": "text", "text": f"{item['question']}\nAnswer with the option's letter only."})
            images = [item["image"].convert("RGB")] if item["image"] is not None else []
            conversations.append(
                Conversation(
                    {"id": f"{name}-{len(conversations)}"}, empty, [{"role": "user", "content": parts}], images
                )
            )
        replies = [generation.text for generation in backend.generate_many(conversations, seed)]
        correct = [first_letter(reply) == item["answer"] for reply, item in zip(replies, items, strict=True)]
        report[name] = {"items": len(items), "accuracy": sum(correct) / len(correct)}
    return report
