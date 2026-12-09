"""The one eval command: score a model's event logs and answers on a split.

    python -m porcheye.eval.run --model <hub id or path> --dataset <hub dataset or dir> --split test --seed 0

Prints one JSON object: overall metrics, then per source and per task.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from porcheye.dataset import load_clips
from porcheye.eval.backends import (
    Backend,
    Conversation,
    EmptyBackend,
    GoldBackend,
    TransformersBackend,
    VLLMBackend,
)
from porcheye.metrics import grade_answer, score_clip, summarize_scores
from porcheye.records import prompt_rows, zoom_turns
from porcheye.schema import format_clock, parse_clock, parse_output
from porcheye.zoom import MAX_ZOOMS, crop, parse_zoom


def build_backend(args: argparse.Namespace) -> Backend:
    if args.backend == "gold":
        return GoldBackend()
    if args.backend == "empty":
        return EmptyBackend()
    if not args.model:
        raise SystemExit("--model is required for the transformers and vllm backends")
    if args.backend == "vllm":
        api_key = os.environ[args.api_key_env] if args.api_key_env else None
        return VLLMBackend(
            args.base_url, args.model, args.temperature, args.top_p, args.max_new_tokens, args.workers, api_key=api_key
        )
    return TransformersBackend(
        args.model,
        args.temperature,
        args.top_p,
        args.max_new_tokens,
        args.adapter,
        args.chat_template,
        args.batch_size,
    )


def _frame_index(stamps: list[float], stamp: str, tolerance_s: float = 1.0) -> int | None:
    target = parse_clock(stamp)
    index = min(range(len(stamps)), key=lambda i: abs(stamps[i] - target))
    return index if abs(stamps[index] - target) <= tolerance_s else None


def run_conversations(backend: Backend, conversations: list[Conversation], seed: int, max_zooms: int) -> None:
    """Answer every conversation, carrying out each zoom it asks for, turn by turn across the whole batch.

    A conversation ends at its first reply that is not a valid zoom request; a request past `max_zooms`, or for
    a time no keyframe has, ends it with that request as its answer, which then scores as invalid.
    """
    open_ = list(conversations)
    for turn in range(max_zooms + 1):
        if not open_:
            break
        replies = backend.generate_many(open_, seed)
        still_open = []
        for conversation, reply in zip(open_, replies, strict=True):
            conversation.turns.append(reply)
            request = parse_zoom(reply.text) if turn < max_zooms else None
            frames = sorted(conversation.clip.frames, key=lambda frame: frame.time)
            index = _frame_index([frame.time for frame in frames], request.time) if request else None
            if request is None or index is None:
                continue
            request = type(request)(format_clock(frames[index].time), request.box)
            turns, _ = zoom_turns(request, frames[index].image)
            conversation.messages.extend(turns)
            conversation.images.append(crop(conversation.images[index], request.box))
            still_open.append(conversation)
        open_ = still_open


def evaluate(args: argparse.Namespace, backend: Backend) -> dict[str, Any]:
    clips = load_clips(args.dataset, args.split, args.limit)
    conversations = []
    for clip in clips:
        for row in prompt_rows(clip, args.max_questions):
            images = [Image.open(path).convert("RGB") for path in row["images"]]
            conversations.append(Conversation(row, clip, [dict(m) for m in row["messages"]], images))
    run_conversations(backend, conversations, args.seed, args.max_zooms)

    scores_by: dict[str, list] = defaultdict(list)
    answers_by: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    tokens: list[int] = []
    latencies: list[float] = []
    zooms: list[int] = []
    predictions = []
    for conversation in conversations:
        row, clip, final = conversation.row, conversation.clip, conversation.turns[-1]
        parsed = parse_output(final.text)
        used = [turn.completion_tokens for turn in conversation.turns if turn.completion_tokens is not None]
        if used:
            tokens.append(sum(used))
        latencies.append(sum(turn.latency_s for turn in conversation.turns))
        zooms.append(len(conversation.turns) - 1)
        record: dict[str, Any] = {
            "id": row["id"],
            "task": row["task"],
            "source": clip.source,
            "zooms": len(conversation.turns) - 1,
            "replies": [turn.text for turn in conversation.turns],
            "errors": parsed.errors,
        }
        if row["question"] is None:
            score = score_clip(parsed, clip.events, clip.source)
            for key in ("all", f"source:{clip.source}"):
                scores_by[key].append(score)
        else:
            correct = grade_answer(row["answer_kind"], row["answer_value_json"], parsed.answer)
            for key in ("all", f"source:{clip.source}"):
                answers_by[key].append((row["answer_kind"], correct))
            record["correct"] = correct
        predictions.append(record)
    report: dict[str, Any] = {
        "config": {key: value for key, value in vars(args).items() if key not in {"out", "predictions"}},
        "overall": summarize_scores(scores_by["all"], answers_by["all"]),
        "by_source": {
            key.split(":", 1)[1]: summarize_scores(scores_by[key], answers_by[key])
            for key in sorted(set(scores_by) | set(answers_by))
            if key.startswith("source:")
        },
        "efficiency": {
            "mean_completion_tokens_per_row": sum(tokens) / len(tokens) if tokens else None,
            "mean_latency_s_per_row": sum(latencies) / len(latencies) if latencies else None,
            "mean_zooms_per_row": sum(zooms) / len(zooms) if zooms else None,
            "rows_with_a_zoom": sum(z > 0 for z in zooms) / len(zooms) if zooms else None,
        },
    }
    if args.predictions:
        Path(args.predictions).write_text("".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="Hub id or local path of the model")
    parser.add_argument("--adapter", help="a LoRA adapter (Hub id or path) to apply on --model")
    parser.add_argument("--chat-template", help="a .jinja file that replaces the processor's template, as in training")
    parser.add_argument("--dataset", required=True, help="Hub dataset id or local dataset root")
    parser.add_argument("--split", default="test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=["transformers", "vllm", "gold", "empty"], default="transformers")
    parser.add_argument(
        "--base-url", default="http://localhost:8000/v1", help="OpenAI-compatible endpoint for --backend vllm"
    )
    parser.add_argument("--api-key-env", help="environment variable that holds the API key of a hosted endpoint")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-questions", type=int, default=2, help="questions per clip besides the event log")
    parser.add_argument("--limit", type=int, help="first N clips only")
    parser.add_argument(
        "--max-zooms", type=int, default=MAX_ZOOMS, help="zoom requests a row may make; 0 turns zoom off"
    )
    parser.add_argument("--workers", type=int, default=1, help="requests in flight (for --backend vllm)")
    parser.add_argument(
        "--batch-size", type=int, default=8, help="rows per generate call (for --backend transformers)"
    )
    parser.add_argument("--out", help="also write the report here")
    parser.add_argument("--predictions", help="write every reply and its grade as JSONL here")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    report = evaluate(args, build_backend(args))
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    return report


if __name__ == "__main__":
    main()
