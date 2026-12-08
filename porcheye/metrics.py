"""Scoring event logs and answers against ground truth, per clip and aggregated."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from porcheye.schema import EVENT_TYPES, Event, ParsedOutput, parse_clock

MATCH_WINDOW_S = 15.0
TIME_ANSWER_TOLERANCE_S = 15.0
_UNMATCHABLE = 1e9
_CLOCK_IN_TEXT = re.compile(r"\b(\d{1,2}:\d{2}:\d{2})\b")
_INT_IN_TEXT = re.compile(r"\b(\d+)\b")
_NUMBER_WORDS = {"zero": 0, "no": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def match_events(
    predicted: Sequence[Event], gold: Sequence[Event], window: float = MATCH_WINDOW_S
) -> list[tuple[int, int]]:
    """Optimal one-to-one pairs (predicted index, gold index) of the same type whose starts lie within `window` s."""
    if not predicted or not gold:
        return []
    cost = np.full((len(predicted), len(gold)), _UNMATCHABLE)
    for i, pred in enumerate(predicted):
        for j, true in enumerate(gold):
            gap = abs(pred.start - true.start)
            if pred.type == true.type and gap <= window:
                cost[i, j] = gap
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if cost[i, j] < _UNMATCHABLE]


@dataclass
class ClipScore:
    """Counts for one clip; everything aggregates by summing."""

    source: str
    valid: bool
    gold_empty: bool
    predicted_any: bool
    tp: Counter = field(default_factory=Counter)
    fp: Counter = field(default_factory=Counter)
    fn: Counter = field(default_factory=Counter)
    start_errors: list[float] = field(default_factory=list)
    end_errors: list[float] = field(default_factory=list)
    species_hits: int = 0
    species_total: int = 0


def score_clip(parsed: ParsedOutput, gold: Sequence[Event], source: str, window: float = MATCH_WINDOW_S) -> ClipScore:
    score = ClipScore(source=source, valid=parsed.valid, gold_empty=not gold, predicted_any=bool(parsed.events))
    pairs = match_events(parsed.events, gold, window)
    matched_pred = {i for i, _ in pairs}
    matched_gold = {j for _, j in pairs}
    for i, j in pairs:
        pred, true = parsed.events[i], gold[j]
        score.tp[true.type] += 1
        score.start_errors.append(abs(pred.start - true.start))
        score.end_errors.append(abs(pred.end - true.end))
        if true.species:
            score.species_total += 1
            score.species_hits += bool(pred.species) and _same_text(pred.species, true.species)
    for i, pred in enumerate(parsed.events):
        if i not in matched_pred:
            score.fp[pred.type] += 1
    for j, true in enumerate(gold):
        if j not in matched_gold:
            score.fn[true.type] += 1
    return score


def _same_text(a: str, b: str) -> bool:
    a, b = a.strip().lower(), b.strip().lower()
    return a in b or b in a


def grade_answer(kind: str, value_json: str, answer: str | None) -> bool:
    """Whether a free-text answer matches the typed ground truth of its question."""
    value = json.loads(value_json)
    text = (answer or "").strip().lower()
    if kind == "yes_no":
        return text.startswith("yes" if value else "no")
    if kind == "count":
        found = _INT_IN_TEXT.search(text)
        if found:
            return int(found.group(1)) == value
        first = text.split()[0].strip(".,") if text.split() else ""
        return _NUMBER_WORDS.get(first) == value
    if kind == "time":
        stamps = _CLOCK_IN_TEXT.findall(text)
        if value is None:
            return not stamps
        return bool(stamps) and abs(parse_clock(stamps[0]) - value) <= TIME_ANSWER_TOLERANCE_S
    if kind == "text":
        return bool(text) and _same_text(text, str(value))
    raise ValueError(f"unknown question kind {kind!r}")


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _micro_f1(scores: Sequence[ClipScore]) -> float:
    tp = sum(sum(s.tp.values()) for s in scores)
    fp = sum(sum(s.fp.values()) for s in scores)
    fn = sum(sum(s.fn.values()) for s in scores)
    return _prf(tp, fp, fn)[2]


def bootstrap_ci(scores: Sequence[ClipScore], iterations: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of micro F1, resampling clips."""
    if not scores:
        return (0.0, 0.0)
    rng = random.Random(seed)
    samples = sorted(_micro_f1([scores[rng.randrange(len(scores))] for _ in scores]) for _ in range(iterations))
    return samples[int(0.025 * iterations)], samples[int(0.975 * iterations) - 1]


def summarize_scores(scores: Sequence[ClipScore], answers: Iterable[tuple[str, bool]] = ()) -> dict[str, Any]:
    """Headline metrics for a set of clips and graded answers ((kind, correct) pairs)."""
    tp = sum(sum(s.tp.values()) for s in scores)
    fp = sum(sum(s.fp.values()) for s in scores)
    fn = sum(sum(s.fn.values()) for s in scores)
    precision, recall, f1 = _prf(tp, fp, fn)
    per_type = {}
    for kind in EVENT_TYPES:
        k_tp, k_fp, k_fn = (sum(getattr(s, name)[kind] for s in scores) for name in ("tp", "fp", "fn"))
        if k_tp + k_fp + k_fn:
            per_type[kind] = {
                "precision": _prf(k_tp, k_fp, k_fn)[0],
                "recall": _prf(k_tp, k_fp, k_fn)[1],
                "f1": _prf(k_tp, k_fp, k_fn)[2],
                "support": k_tp + k_fn,
            }
    supported = [value["f1"] for value in per_type.values() if value["support"]]
    empty = [s for s in scores if s.gold_empty]
    start_errors = [e for s in scores for e in s.start_errors]
    end_errors = [e for s in scores for e in s.end_errors]
    species_total = sum(s.species_total for s in scores)
    graded = list(answers)
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for kind, correct in graded:
        by_kind[kind].append(correct)
    low, high = bootstrap_ci(scores)
    return {
        "clips": len(scores),
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "event_f1_ci95": [low, high],
        "event_macro_f1": float(np.mean(supported)) if supported else None,
        "per_type": per_type,
        "start_mae_s": float(np.mean(start_errors)) if start_errors else None,
        "end_mae_s": float(np.mean(end_errors)) if end_errors else None,
        "false_alert_rate": sum(s.predicted_any for s in empty) / len(empty) if empty else None,
        "empty_clips": len(empty),
        "json_valid_rate": sum(s.valid for s in scores) / len(scores) if scores else None,
        "species_accuracy": sum(s.species_hits for s in scores) / species_total if species_total else None,
        "qa_accuracy": sum(correct for _, correct in graded) / len(graded) if graded else None,
        "qa_accuracy_by_kind": {kind: sum(values) / len(values) for kind, values in sorted(by_kind.items())},
        "questions": len(graded),
    }
