"""Rewards for offline GRPO: how good one reply is for its row, from the same scoring the eval reports.

An event-log reply earns its clip's event F1, a share for timing and species on the events it matched, and loses
for invalid JSON; a question reply earns 1 when graded correct. Each zoom costs `ZOOM_COST`, so a zoom pays only when
it changes the answer.
"""

from __future__ import annotations

from porcheye.find import FIND_KINDS, score_find
from porcheye.metrics import MATCH_WINDOW_S, grade_answer, score_clip
from porcheye.schema import Clip, parse_output

INVALID = -1.0
ZOOM_COST = 0.05
TIMING_WEIGHT = 0.2
SPECIES_WEIGHT = 0.1
SPECIES_SHARE = 0.4  # of an identify question's reward; the rest is box overlap


def log_reward(text: str, clip: Clip) -> float:
    """Event F1 (1.0 for a correct empty log), plus timing and species credit on matched events; -1 if invalid."""
    parsed = parse_output(text)
    if not parsed.valid:
        return INVALID
    score = score_clip(parsed, clip.events, clip.source)
    tp, fp, fn = (sum(getattr(score, name).values()) for name in ("tp", "fp", "fn"))
    f1 = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    errors = score.start_errors + score.end_errors
    timing = (
        sum(max(0.0, 1 - e / MATCH_WINDOW_S) for e in errors) / len(errors) if errors else float(tp + fp + fn == 0)
    )
    species = score.species_hits / score.species_total if score.species_total else 1.0
    return f1 * (1 - TIMING_WEIGHT * (1 - timing) - SPECIES_WEIGHT * (1 - species))


def answer_reward(text: str, kind: str, value_json: str) -> float:
    parsed = parse_output(text)
    if not parsed.valid:
        return INVALID
    return float(grade_answer(kind, value_json, parsed.answer))


def find_reward(text: str, kind: str, value_json: str) -> float:
    """Box overlap in the named frame (with species credit for an identify question), 1 for a correct "not
    visible", and -1 for a reply with no usable JSON."""
    score = score_find(text, kind, value_json)
    if not score["valid"]:
        return INVALID
    if kind == "absent":
        return float(score["correct"])
    if kind == "identify":
        return (1 - SPECIES_SHARE) * score["iou"] + SPECIES_SHARE * float(bool(score["species_ok"]))
    return score["iou"]


def row_reward(text: str, row: dict, clip: Clip, zooms: int) -> float:
    """The reward of the final reply `text` to `row`, after `zooms` zoom requests."""
    if row["answer_kind"] in FIND_KINDS:
        base = find_reward(text, row["answer_kind"], row["answer_value_json"])
    elif row["question"] is None:
        base = log_reward(text, clip)
    else:
        base = answer_reward(text, row["answer_kind"], row["answer_value_json"])
    return base - ZOOM_COST * zooms
