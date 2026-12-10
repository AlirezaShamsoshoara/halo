"""The one eval command: score a model's event logs and answers on a split.

    python -m porcheye.eval.run --model <hub id or path> --dataset <hub dataset or dir> --split test --seed 0

Prints one JSON object: overall metrics, then per source and per task.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from porcheye import tracking
from porcheye.dataset import load_clips
from porcheye.eval.backends import (
    Backend,
    Conversation,
    EmptyBackend,
    GoldBackend,
    TransformersBackend,
    VLLMBackend,
)
from porcheye.find import find_rows, score_find, summarize_find, target_area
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
            args.base_url,
            args.model,
            args.temperature,
            args.top_p,
            args.max_new_tokens,
            args.workers,
            api_key=api_key,
            extra_body=json.loads(args.extra_body) if args.extra_body else None,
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
            source = conversation.sources[index] if conversation.sources else conversation.images[index]
            conversation.images.append(crop(source, request.box))
            still_open.append(conversation)
        open_ = still_open


def per_source_sample(clips: list, count: int, seed: int = 1234) -> list:
    """A fixed draw of at most `count` clips per source, the same for every model it compares."""
    by_source: dict[str, list] = defaultdict(list)
    for clip in clips:
        by_source[clip.source].append(clip)
    rng = random.Random(seed)
    return [
        c
        for _, group in sorted(by_source.items())
        for c in sorted(rng.sample(group, min(count, len(group))), key=lambda c: c.id)
    ]


def evaluate(args: argparse.Namespace, backend: Backend) -> dict[str, Any]:
    clips = load_clips(args.dataset, args.split, args.limit)
    if args.max_frames:  # hosted APIs cap images per request; a clip plus its zoom crops must fit
        clips = [clip for clip in clips if len(clip.frames) <= args.max_frames]
    if args.per_source:
        clips = per_source_sample(clips, args.per_source)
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
    if args.wandb_run:
        log_to_wandb(args, report, conversations)
    return report


def _event_lines(events) -> str:
    return (
        "\n".join(
            f"{format_clock(e.start)} {e.type}" + (f" ({e.species})" if e.species else "")
            for e in sorted(events, key=lambda e: e.start)
        )
        or "(none)"
    )


def log_to_wandb(args: argparse.Namespace, report: dict[str, Any], conversations: list[Conversation]) -> None:
    """One W&B run: every metric, the per-type table, and the first `--wandb-examples` log rows with their frames,
    zoom crops, gold events and the model's events."""
    run = tracking.start_run("eval", args.wandb_run, report["config"])
    scalars = tracking.flat_scalars({k: report[k] for k in ("overall", "by_source", "efficiency")})
    run.log(scalars)
    run.summary.update(scalars)
    per_type = report["overall"].get("per_type") or {}
    tracking.table(
        run,
        "per_type",
        ["type", "precision", "recall", "f1", "support"],
        [[kind, v.get("precision"), v.get("recall"), v["f1"], v["support"]] for kind, v in sorted(per_type.items())],
    )
    rows = []
    for conversation in [c for c in conversations if c.row["question"] is None][: args.wandb_examples]:
        frames = len(conversation.clip.frames)
        parsed = parse_output(conversation.turns[-1].text)
        crops = conversation.images[frames:]
        rows.append(
            [
                conversation.row["id"],
                conversation.clip.source,
                tracking.picture(tracking.strip(conversation.images[:frames])),
                tracking.picture(tracking.strip(crops)) if crops else None,
                len(crops),
                _event_lines(conversation.clip.events),
                _event_lines(parsed.events),
                "; ".join(parsed.errors),
                conversation.turns[-1].text,
            ]
        )
    tracking.table(
        run,
        "examples",
        ["id", "source", "frames", "zoom crops", "zooms", "gold", "predicted", "errors", "reply"],
        rows,
    )
    run.finish()


def evaluate_find(args: argparse.Namespace, backend: Backend) -> dict[str, Any]:
    """The find-and-show eval: each find question through the zoom loop, scored by box overlap."""
    clips = load_clips(args.dataset, args.split, args.limit)
    if args.per_source:
        clips = per_source_sample(clips, args.per_source)
    conversations = []
    for clip in clips:
        frames = sorted(clip.frames, key=lambda frame: frame.time)
        sources = [Image.open(frame.full or frame.image).convert("RGB") for frame in frames]
        for row in find_rows(clip):
            images = [Image.open(path).convert("RGB") for path in row["images"]]
            messages = [dict(m) for m in row["messages"]]
            conversations.append(Conversation(row, clip, messages, images, sources=sources))
    run_conversations(backend, conversations, args.seed, args.max_zooms)
    records = []
    for conversation in conversations:
        row = conversation.row
        score = score_find(conversation.turns[-1].text, row["answer_kind"], row["answer_value_json"])
        records.append(
            score
            | {
                "id": row["id"],
                "kind": row["answer_kind"],
                "source": conversation.clip.source,
                "area": target_area(row["answer_value_json"]),
                "zooms": len(conversation.turns) - 1,
                "replies": [turn.text for turn in conversation.turns],
            }
        )
    report: dict[str, Any] = {
        "config": {key: value for key, value in vars(args).items() if key not in {"out", "predictions"}},
        **summarize_find(records),
    }
    if args.predictions:
        Path(args.predictions).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if args.wandb_run:
        run = tracking.start_run("eval-find", args.wandb_run, report["config"])
        scalars = tracking.flat_scalars({k: v for k, v in report.items() if k != "config"})
        run.log(scalars)
        run.summary.update(scalars)
        examples = []
        for conversation, record in list(zip(conversations, records, strict=True))[: args.wandb_examples]:
            frames = len(conversation.clip.frames)
            crops = conversation.images[frames:]
            examples.append(
                [
                    record["id"],
                    conversation.row["question"],
                    tracking.picture(tracking.strip(conversation.images[:frames])),
                    tracking.picture(tracking.strip(crops)) if crops else None,
                    record["iou"],
                    record["correct"],
                    record["replies"][-1],
                ]
            )
        tracking.table(run, "examples", ["id", "request", "frames", "zoom crops", "iou", "correct", "reply"], examples)
        run.finish()
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="Hub id or local path of the model")
    parser.add_argument("--adapter", help="a LoRA adapter (Hub id or path) to apply on --model")
    parser.add_argument("--chat-template", help="a .jinja file that replaces the processor's template, as in training")
    parser.add_argument("--dataset", required=True, help="Hub dataset id or local dataset root")
    parser.add_argument("--split", default="test")
    parser.add_argument("--task", choices=["log", "find"], default="log", help="the event log, or find and show")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=["transformers", "vllm", "gold", "empty"], default="transformers")
    parser.add_argument(
        "--base-url", default="http://localhost:8000/v1", help="OpenAI-compatible endpoint for --backend vllm"
    )
    parser.add_argument("--api-key-env", help="environment variable that holds the API key of a hosted endpoint")
    parser.add_argument("--extra-body", help="JSON merged into each request, e.g. a hosted API's reasoning switch")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-questions", type=int, default=2, help="questions per clip besides the event log")
    parser.add_argument("--limit", type=int, help="first N clips only")
    parser.add_argument("--per-source", type=int, help="a fixed seeded draw of at most N clips per source")
    parser.add_argument("--max-frames", type=int, help="only clips with at most N keyframes (before the draw)")
    parser.add_argument(
        "--max-zooms", type=int, default=MAX_ZOOMS, help="zoom requests a row may make; 0 turns zoom off"
    )
    parser.add_argument("--workers", type=int, default=1, help="requests in flight (for --backend vllm)")
    parser.add_argument(
        "--batch-size", type=int, default=8, help="rows per generate call (for --backend transformers)"
    )
    parser.add_argument("--out", help="also write the report here")
    parser.add_argument("--wandb-run", help="also log the report and examples as this W&B run (needs WANDB_API_KEY)")
    parser.add_argument(
        "--wandb-examples", type=int, default=48, help="event-log rows shown in the W&B examples table"
    )
    parser.add_argument("--predictions", help="write every reply and its grade as JSONL here")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    report = (evaluate_find if args.task == "find" else evaluate)(args, build_backend(args))
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    return report


if __name__ == "__main__":
    main()
