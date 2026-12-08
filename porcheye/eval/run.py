"""The one eval command: score a model's event logs and answers on a split.

    python -m porcheye.eval.run --model <hub id or path> --dataset <hub dataset or dir> --split test --seed 0

Prints one JSON object: overall metrics, then per source and per task.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from porcheye.dataset import load_clips
from porcheye.eval.backends import Backend, EmptyBackend, GoldBackend, TransformersBackend, VLLMBackend
from porcheye.metrics import grade_answer, score_clip, summarize_scores
from porcheye.records import prompt_rows
from porcheye.schema import parse_output


def build_backend(args: argparse.Namespace) -> Backend:
    if args.backend == "gold":
        return GoldBackend()
    if args.backend == "empty":
        return EmptyBackend()
    if not args.model:
        raise SystemExit("--model is required for the transformers and vllm backends")
    if args.backend == "vllm":
        return VLLMBackend(args.base_url, args.model, args.temperature, args.top_p, args.max_new_tokens)
    return TransformersBackend(
        args.model, args.temperature, args.top_p, args.max_new_tokens, args.adapter, args.chat_template
    )


def evaluate(args: argparse.Namespace, backend: Backend) -> dict[str, Any]:
    clips = load_clips(args.dataset, args.split, args.limit)
    work = [(clip, row) for clip in clips for row in prompt_rows(clip, args.max_questions)]
    if isinstance(backend, TransformersBackend) and args.batch_size > 1:
        generations = []
        for start in range(0, len(work), args.batch_size):
            generations.extend(
                backend.generate_batch([row for _, row in work[start : start + args.batch_size]], args.seed)
            )
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            generations = list(pool.map(lambda item: backend.generate(item[1], item[0], args.seed), work))
    scores_by: dict[str, list] = defaultdict(list)
    answers_by: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    tokens: list[int] = []
    latencies: list[float] = []
    predictions = []
    for (clip, row), generation in zip(work, generations, strict=True):
        parsed = parse_output(generation.text)
        if generation.completion_tokens is not None:
            tokens.append(generation.completion_tokens)
        latencies.append(generation.latency_s)
        record: dict[str, Any] = {
            "id": row["id"],
            "task": row["task"],
            "source": clip.source,
            "reply": generation.text,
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
            "mean_completion_tokens": sum(tokens) / len(tokens) if tokens else None,
            "mean_latency_s": sum(latencies) / len(latencies) if latencies else None,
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
    parser.add_argument("--base-url", default="http://localhost:8000", help="vLLM server for --backend vllm")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-questions", type=int, default=2, help="questions per clip besides the event log")
    parser.add_argument("--limit", type=int, help="first N clips only")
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
