"""Score saved predictions again on a subset of their clips, so models scored on different sets compare fairly.

    python -m porcheye.eval.rescore --predictions <run>/test-seed0.predictions.jsonl --dataset <dataset> \
        --per-source 80 --max-frames 14

Selects clips exactly as `porcheye.eval.run` does with the same flags and scores the event-log rows only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from porcheye.dataset import load_clips
from porcheye.eval.run import per_source_sample
from porcheye.metrics import score_clip, summarize_scores
from porcheye.schema import parse_output


def rescore(
    predictions: Path,
    dataset: str,
    split: str,
    per_source: int | None,
    max_frames: int | None,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Event-log scores of saved replies on the selected clips, leaving out the clips in `exclude` after the
    selection, so a run scored on a draw keeps its draw."""
    clips = load_clips(dataset, split)
    if max_frames:
        clips = [clip for clip in clips if len(clip.frames) <= max_frames]
    if per_source:
        clips = per_source_sample(clips, per_source)
    clips = [clip for clip in clips if clip.id not in exclude]
    replies = {}
    for line in predictions.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["task"] == "log":
            replies[record["id"]] = record["replies"][-1]
    missing = [clip.id for clip in clips if f"{clip.id}:log" not in replies]
    if missing:
        raise SystemExit(f"{len(missing)} selected clips have no prediction, e.g. {missing[:3]}")
    scores: dict[str, list] = defaultdict(list)
    for clip in clips:
        score = score_clip(parse_output(replies[f"{clip.id}:log"]), clip.events, clip.source)
        scores["all"].append(score)
        scores[clip.source].append(score)
        if clip.meta.get("template"):
            held_out = "held-out" if clip.meta.get("held_out") or clip.id.endswith("-h") else "seen"
            scores[f"template:{clip.meta['template']} ({held_out})"].append(score)
    return {
        "overall": summarize_scores(scores["all"]),
        "by_source": {
            name: summarize_scores(s) for name, s in sorted(scores.items()) if name != "all" and ":" not in name
        },
        "by_template": {
            name.split(":", 1)[1]: summarize_scores(s)
            for name, s in sorted(scores.items())
            if name.startswith("template:")
        },
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-source", type=int)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)
    report = rescore(args.predictions, args.dataset, args.split, args.per_source, args.max_frames)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    main()
