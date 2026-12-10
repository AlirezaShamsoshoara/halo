"""Find and show: the user names something, the model picks the keyframe and box that show it, zooming if it needs to.

The model sees small overview frames; a zoom returns a crop of the full-resolution frame. A reply is one JSON
object `{"answer": "...", "evidence": {"time": "HH:MM:SS", "box": [x0, y0, x1, y1]} | null}`, and the box it
names is what the app crops and shows. Ground truth is the labeled boxes each source carries (Caltech Camera Traps'
annotators, the pixels each synthetic edit changed, MEVA's tracks and detector); a question is scored by how well the
evidence box overlaps a true box in the frame it names.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Any

from porcheye.schema import Clip, Question, find_json_payload, format_clock, parse_clock
from porcheye.zoom import MAX_ZOOMS, expand_box

OVERVIEW_SIDE = 384  # the frames the model sees; zoom crops come from the full-resolution copy
HIT_IOU = 0.5
SMALL_AREA = 0.01  # a target under this share of the frame counts as small in the report
NEGATIVE_SHARE = 0.15
FIND_KINDS = ("locate", "identify", "absent")

FIND_INSTRUCTION = f"""You are a home security camera assistant. The images above are small keyframes from one camera, each preceded by the time it was taken. The user asks you to find something in them.

Reply with one JSON object and nothing else:
{{"answer": "...", "evidence": {{"time": "HH:MM:SS", "box": [x0, y0, x1, y1]}}}}
- evidence is the one keyframe and region that best shows what was asked for: time is a frame stamp, box is in 0-1000 coordinates of that frame (x left to right, y top to bottom), tight around it.
- answer is one short sentence that answers the request.
- If nothing in the frames matches, reply {{"answer": "Not visible.", "evidence": null}}.
- Describe people only by their role and actions. Never guess identity, age, gender, ethnicity or intent.

You may look closer first. To zoom into one keyframe at full resolution, reply with only:
{{"tool": "zoom", "time": "HH:MM:SS", "box": [x0, y0, x1, y1]}}
The enlarged region comes back as an image; then answer as above or zoom again. Zoom at most {MAX_ZOOMS} times, and only when a detail is too small to tell."""

ANIMALS = ("opossum", "rabbit", "cat", "deer", "bird", "raccoon", "coyote", "bobcat", "squirrel", "dog", "rodent",
           "fox", "skunk", "mountain lion")  # fmt: skip
_REQUESTS = {
    "package": ("Show me the package.", "Where is the package?", "Was a box left at the door? Show me."),
    "person": ("Show me the person.", "Who came to the door? Show me where.", "Show me the person who came by."),
    "vehicle": ("Show me the car.", "Show me the vehicle in the driveway."),
    "bag": ("Show me the bag.", "Where is the bag?"),
}
_ANIMAL_REQUESTS = ("What animal is this? Show me where.", "Show me the animal and tell me what it is.")


def category(label: str) -> str | None:
    """The find category of an object label: package, person, vehicle, bag, or an animal's species."""
    text = label.lower()
    if text in ANIMALS:
        return text
    if text.startswith(("a cardboard box", "cardboard box")):
        return "package"
    if text == "bag":
        return "bag"
    if text == "person" or any(word in text for word in ("courier", "mail carrier", "person", "visitor", "resident")):
        return "person"
    if text.startswith("a car") and "street" not in text:
        return "vehicle"
    return next((animal for animal in ANIMALS if f" {animal} " in f" {text} "), None)


def targets(clip: Clip) -> dict[str, dict[str, list[list[int]]]]:
    """Per category, the keyframes (by stamp) that show it and their boxes."""
    found: dict[str, dict[str, list[list[int]]]] = {}
    for frame in clip.frames:
        for obj in frame.objects:
            kind = category(obj.get("label", ""))
            if kind and "box" in obj:
                found.setdefault(kind, {}).setdefault(format_clock(frame.time), []).append(list(obj["box"]))
    return found


def find_questions(clip: Clip, rng: random.Random, count: int = 2) -> list[Question]:
    """Up to `count` find questions about what the clip shows, and now and then one about something it does not."""
    present = targets(clip)
    questions = []
    for kind in rng.sample(sorted(present), min(count, len(present))):
        if kind in _REQUESTS:
            text, value = rng.choice(_REQUESTS[kind]), {"category": kind, "frames": present[kind]}
            questions.append(Question(text, "locate", f"See the {kind}.", value))
        else:
            value = {"category": "animal", "species": kind, "frames": present[kind]}
            questions.append(Question(rng.choice(_ANIMAL_REQUESTS), "identify", f"A {kind}.", value))
    absent = [kind for kind in ("package", "vehicle") if kind not in present]
    if absent and rng.random() < NEGATIVE_SHARE and clip.source == "synthetic":
        kind = rng.choice(absent)
        questions.append(Question(rng.choice(_REQUESTS[kind]), "absent", "Not visible.", {"category": kind}))
    return questions


def find_rows(clip: Clip) -> list[dict[str, Any]]:
    """One prompt row per find question: overview frames, the instruction, then the request."""
    frames = sorted(clip.frames, key=lambda frame: frame.time)
    rows = []
    for index, question in enumerate(clip.questions):
        parts: list[dict[str, Any]] = []
        for frame in frames:
            parts += [{"type": "text", "text": f"[{format_clock(frame.time)}]"}, {"type": "image"}]
        parts.append({"type": "text", "text": f"{FIND_INSTRUCTION}\n\nRequest: {question.text}"})
        rows.append(
            {
                "id": f"{clip.id}:find{index}",
                "clip_id": clip.id,
                "source": clip.source,
                "camera": clip.camera,
                "split": clip.split,
                "task": f"find_{question.kind}",
                "messages": [{"role": "user", "content": parts}],
                "images": [frame.image for frame in frames],
                "question": question.text,
                "answer_kind": question.kind,
                "answer_value_json": json.dumps(question.value),
            }
        )
    return rows


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def parse_find(text: str) -> dict[str, Any]:
    """The answer and evidence of a find reply; `valid` is False when it holds no usable JSON object."""
    payload = find_json_payload(text)
    if isinstance(payload, str) or "evidence" not in payload:
        return {"valid": False, "answer": None, "time": None, "box": None}
    evidence = payload.get("evidence")
    if evidence is None:
        return {"valid": True, "answer": str(payload.get("answer") or ""), "time": None, "box": None}
    try:
        stamp = format_clock(parse_clock(str(evidence["time"])))
        box = [float(v) for v in evidence["box"]]
    except (KeyError, TypeError, ValueError):
        return {"valid": False, "answer": str(payload.get("answer") or ""), "time": None, "box": None}
    if len(box) != 4:
        return {"valid": False, "answer": str(payload.get("answer") or ""), "time": None, "box": None}
    return {"valid": True, "answer": str(payload.get("answer") or ""), "time": stamp, "box": box}


def score_find(text: str, kind: str, value_json: str) -> dict[str, Any]:
    """How a find reply did: overlap with the best true box in the frame it names, the frame and species right."""
    value = json.loads(value_json)
    found = parse_find(text)
    out = {"valid": found["valid"], "iou": 0.0, "frame_ok": False, "hit": False, "species_ok": None, "correct": False}
    if not found["valid"]:
        return out
    if kind == "absent":
        out["correct"] = found["box"] is None
        return out
    boxes = value["frames"].get(found["time"], []) if found["time"] else []
    out["frame_ok"] = bool(boxes)
    out["iou"] = max((iou(found["box"], box) for box in boxes), default=0.0)
    out["hit"] = out["iou"] >= HIT_IOU
    out["correct"] = out["hit"]
    if kind == "identify":
        out["species_ok"] = value["species"] in (found["answer"] or "").lower()
        out["correct"] = out["hit"] and out["species_ok"]
    return out


def target_area(value_json: str) -> float:
    """The area share of the largest true box, which sets whether the target counts as small."""
    value = json.loads(value_json)
    boxes = [box for frame_boxes in value.get("frames", {}).values() for box in frame_boxes]
    return max(((b[2] - b[0]) * (b[3] - b[1]) / 1e6 for b in boxes), default=0.0)


def summarize_find(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Find metrics over scored rows (each a `score_find` result plus `kind`, `area` and `zooms`)."""

    def group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        located = [r for r in rows if r["kind"] != "absent"]
        identify = [r for r in rows if r["kind"] == "identify"]
        absent = [r for r in rows if r["kind"] == "absent"]
        return {
            "rows": len(rows),
            "valid_rate": sum(r["valid"] for r in rows) / len(rows) if rows else None,
            "hit_rate": sum(r["hit"] for r in located) / len(located) if located else None,
            "mean_iou": sum(r["iou"] for r in located) / len(located) if located else None,
            "frame_accuracy": sum(r["frame_ok"] for r in located) / len(located) if located else None,
            "species_accuracy": sum(bool(r["species_ok"]) for r in identify) / len(identify) if identify else None,
            "absent_accuracy": sum(r["correct"] for r in absent) / len(absent) if absent else None,
            "zoom_rate": sum(r["zooms"] > 0 for r in rows) / len(rows) if rows else None,
        }

    small = [r for r in records if r["kind"] != "absent" and r["area"] < SMALL_AREA]
    large = [r for r in records if r["kind"] != "absent" and r["area"] >= SMALL_AREA]
    by_source: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_source.setdefault(record["source"], []).append(record)
    return {
        "overall": group(records),
        "small_targets": group(small),
        "large_targets": group(large),
        "by_source": {name: group(rows) for name, rows in sorted(by_source.items())},
    }


def demonstration(clip: Clip, question: Question) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """A target reply to a find question: the zoom request to make first (None to answer directly), and the
    answer. The evidence is the true box in the frame that shows it largest; a target under 4% of that frame gets a
    zoom on its surroundings first."""
    if question.kind == "absent":
        return None, {"answer": "Not visible.", "evidence": None}
    boxes = [(stamp, box) for stamp, frame_boxes in question.value["frames"].items() for box in frame_boxes]
    stamp, box = max(boxes, key=lambda item: (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]))
    area = (box[2] - box[0]) * (box[3] - box[1]) / 1e6
    if question.kind == "identify":
        answer = f"A {question.value['species']}, at {stamp}."
    else:
        answer = f"The {question.value['category']} is in the frame at {stamp}."
    reply = {"answer": answer, "evidence": {"time": stamp, "box": [round(v) for v in box]}}
    zoom = {"tool": "zoom", "time": stamp, "box": list(expand_box(box))} if area < 0.04 else None
    return zoom, reply
