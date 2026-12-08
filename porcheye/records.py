"""Training and eval rows in Halo's SFT-VLM shape: timestamped image parts, then the instruction."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from porcheye.schema import (
    ACTORS,
    EVENT_TYPES,
    OBJECTS,
    ZONES,
    Clip,
    Event,
    Frame,
    Question,
    format_clock,
    target_json,
)
from porcheye.zoom import ZOOM_INSTRUCTION, ZoomRequest, demonstration_target, request_text, result_caption

INSTRUCTION = f"""You are a home security camera assistant. The images above are keyframes from one camera, each preceded by the time it was taken. Report what happened, using only what is visible.

Reply with one JSON object and nothing else:
{{"events": [{{"type": ..., "start": "HH:MM:SS", "end": "HH:MM:SS", "actor": ..., "object": ..., "zone": ..., "species": ...}}], "summary": "...", "answer": ...}}

- type is one of: {", ".join(EVENT_TYPES)}.
- Times are frame stamps. Arrivals, deliveries and mail: the first frame that shows it. Departures: the last frame that shows the person or vehicle. Pickups: the first frame where the package is being taken or is gone. Animals: start and end are the first and last frames that show the animal. Otherwise end equals start.
- Every person who comes onto the property gets a person_arrives and, once gone, a person_leaves. Ignore people, vehicles and animals that only pass by on the street.
- actor is one of {", ".join(ACTORS)}; object is one of {", ".join(OBJECTS)}; zone is one of {", ".join(ZONES)}; species is for animals only. Leave out a field you cannot tell.
- Describe people only by their role and actions. Never guess identity, age, gender, ethnicity or intent.
- If nothing happened, return an empty events list.
- answer is null unless a question follows. Start a yes/no answer with Yes or No, give counts as digits and times as HH:MM:SS.

{ZOOM_INSTRUCTION}"""

_PHRASES = {
    "person_arrives": "{actor} arrived at the {zone}",
    "person_leaves": "{actor} left the {zone}",
    "package_delivered": "{actor} left {object} at the {zone}",
    "package_picked_up": "{actor} picked up {object} from the {zone}",
    "mail_delivered": "the mail was delivered at the {zone}",
    "vehicle_arrives": "a vehicle arrived in the {zone}",
    "vehicle_leaves": "a vehicle left the {zone}",
    "animal_passes": "{species} passed through the {zone}",
}
_PHRASES_NO_ZONE = {
    "person_arrives": "{actor} arrived",
    "person_leaves": "{actor} left",
    "package_delivered": "{actor} left {object}",
    "package_picked_up": "{actor} picked up {object}",
}
_ACTOR_WORDS = {
    "person": "a person",
    "courier": "a courier",
    "mail_carrier": "a mail carrier",
    "resident": "a resident",
}
_OBJECT_WORDS = {"box": "a box", "envelope": "an envelope", "bag": "a bag"}
_DEFAULT_ZONES = {
    "mail_delivered": "mailbox",
    "vehicle_arrives": "driveway",
    "vehicle_leaves": "driveway",
    "animal_passes": "yard",
}
_MAX_SUMMARY_EVENTS = 4


def summarize(events: Sequence[Event]) -> str:
    """A plain summary that states exactly the events, in order, and nothing else."""
    if not events:
        return "Nothing happened."
    ordered = sorted(events, key=lambda event: (event.start, event.type))
    sentences = []
    for event in ordered[:_MAX_SUMMARY_EVENTS]:
        template = (
            _PHRASES_NO_ZONE[event.type]
            if event.zone is None and event.type in _PHRASES_NO_ZONE
            else _PHRASES[event.type]
        )
        phrase = template.format(
            actor=_ACTOR_WORDS.get(event.actor or "person", "a person"),
            object=_OBJECT_WORDS.get(event.object or "box", "a package"),
            zone=(event.zone or _DEFAULT_ZONES.get(event.type, "front_door")).replace("_", " "),
            species=f"a {event.species}" if event.species else "an animal",
        )
        sentences.append(f"{phrase[0].upper()}{phrase[1:]} at {format_clock(event.start)}.")
    if len(ordered) > _MAX_SUMMARY_EVENTS:
        sentences.append(f"{len(ordered) - _MAX_SUMMARY_EVENTS} more events followed.")
    return " ".join(sentences)


def user_content(frames: Sequence[Frame], question: str | None) -> list[dict[str, Any]]:
    """The user turn: one stamp and one image placeholder per frame, then the instruction."""
    parts: list[dict[str, Any]] = []
    for frame in sorted(frames, key=lambda frame: frame.time):
        parts.append({"type": "text", "text": f"[{format_clock(frame.time)}]"})
        parts.append({"type": "image"})
    tail = INSTRUCTION if question is None else f"{INSTRUCTION}\n\nQuestion: {question}"
    parts.append({"type": "text", "text": tail})
    return parts


def zoom_turns(request: ZoomRequest, frame_image: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The two turns a zoom adds (the request, then the crop it returns) and the crop's image entry.

    The entry names the frame and the box rather than a file: whoever writes the dataset cuts the crop.
    """
    turns = [
        {"role": "assistant", "content": request_text(request)},
        {"role": "user", "content": [{"type": "text", "text": result_caption(request)}, {"type": "image"}]},
    ]
    return turns, {"crop_of": frame_image, "box": list(request.box)}


def _row(clip: Clip, question: Question | None, index: int, with_target: bool, zoom: bool = True) -> dict[str, Any]:
    frames = sorted(clip.frames, key=lambda frame: frame.time)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": user_content(frames, question.text if question else None)}
    ]
    images: list[Any] = [frame.image for frame in frames]
    request = demonstration_target(clip) if (with_target and zoom and question is None) else None
    if request is not None:
        stamps = [format_clock(frame.time) for frame in frames]
        turns, crop_entry = zoom_turns(request, frames[stamps.index(request.time)].image)
        messages.extend(turns)
        images.append(crop_entry)
    summary = clip.meta.get("summary") or summarize(clip.events)
    if with_target:
        messages.append(
            {"role": "assistant", "content": target_json(clip.events, summary, question.answer if question else None)}
        )
    return {
        "id": f"{clip.id}:{'log' if question is None else f'q{index}'}",
        "clip_id": clip.id,
        "source": clip.source,
        "camera": clip.camera,
        "split": clip.split,
        "task": "log" if question is None else f"qa_{question.kind}",
        "messages": messages,
        "images": images,
        "zooms": int(request is not None),
        "question": question.text if question else None,
        "answer_kind": question.kind if question else None,
        "answer_value_json": json.dumps(question.value) if question else None,
    }


def sft_rows(clip: Clip, max_questions: int | None = None, zoom: bool = True) -> list[dict[str, Any]]:
    """One event-log row per clip, zooming where a labeled object is small, plus one row per question."""
    questions = clip.questions if max_questions is None else clip.questions[:max_questions]
    rows = [_row(clip, None, 0, with_target=True, zoom=zoom)]
    rows.extend(_row(clip, question, index, with_target=True) for index, question in enumerate(questions))
    return rows


def prompt_rows(clip: Clip, max_questions: int | None = None) -> list[dict[str, Any]]:
    """The same rows without the assistant turn, for sampling and eval."""
    questions = clip.questions if max_questions is None else clip.questions[:max_questions]
    rows = [_row(clip, None, 0, with_target=False)]
    rows.extend(_row(clip, question, index, with_target=False) for index, question in enumerate(questions))
    return rows
