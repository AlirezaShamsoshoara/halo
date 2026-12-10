"""Event vocabulary, clip records and the model's JSON output contract."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

EVENT_TYPES = (
    "person_arrives",
    "person_leaves",
    "package_delivered",
    "package_picked_up",
    "mail_delivered",
    "vehicle_arrives",
    "vehicle_leaves",
    "animal_passes",
)
ACTORS = ("person", "courier", "mail_carrier", "resident", "vehicle", "animal")
OBJECTS = ("box", "envelope", "bag", "none")
ZONES = ("front_door", "porch", "steps", "mailbox", "driveway", "yard", "street")

SECONDS_PER_DAY = 86_400
_CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})$")


def format_clock(seconds: float) -> str:
    """Seconds since midnight to HH:MM:SS, wrapping at 24 h."""
    total = int(round(seconds)) % SECONDS_PER_DAY
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def parse_clock(text: str) -> int:
    """HH:MM:SS to seconds since midnight; raises ValueError on anything else."""
    match = _CLOCK_RE.match(text.strip())
    if not match:
        raise ValueError(f"not an HH:MM:SS time: {text!r}")
    hours, minutes, secs = (int(part) for part in match.groups())
    if hours > 23 or minutes > 59 or secs > 59:
        raise ValueError(f"time out of range: {text!r}")
    return hours * 3600 + minutes * 60 + secs


@dataclass(frozen=True)
class Event:
    """One event, with times in seconds since midnight."""

    type: str
    start: float
    end: float
    actor: str | None = None
    object: str | None = None
    zone: str | None = None
    species: str | None = None

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {self.type!r}")
        if self.end < self.start:
            raise ValueError(f"event ends before it starts: {self}")

    def to_output(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type, "start": format_clock(self.start), "end": format_clock(self.end)}
        for key in ("actor", "object", "zone", "species"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        return out


@dataclass(frozen=True)
class Frame:
    """A keyframe: its wall-clock time, where its JPEG lives, and the labeled objects it shows.

    Each object is `{"label": str, "box": [x0, y0, x1, y1]}` in 0-1000 coordinates of the frame. `full`, when set,
    is a higher-resolution copy of the same frame that zoom crops are cut from.
    """

    time: float
    image: str
    objects: list[dict[str, Any]] = field(default_factory=list)
    full: str | None = None


@dataclass(frozen=True)
class Question:
    """A question about a clip with its ground-truth answer.

    `kind` selects the grader: yes_no, count, time or text.
    """

    text: str
    kind: str
    answer: str
    value: Any = None


@dataclass
class Clip:
    """A clip: keyframes, ground-truth events and provenance."""

    id: str
    source: str
    camera: str
    split: str
    frames: list[Frame]
    events: list[Event]
    questions: list[Question] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Clip:
        return cls(
            id=data["id"],
            source=data["source"],
            camera=data["camera"],
            split=data["split"],
            frames=[Frame(**frame) for frame in data["frames"]],
            events=[Event(**event) for event in data["events"]],
            questions=[Question(**question) for question in data.get("questions", [])],
            meta=data.get("meta", {}),
        )


def target_json(events: list[Event], summary: str, answer: str | None) -> str:
    """The assistant turn the model is trained to write, events in time order."""
    ordered = sorted(events, key=lambda event: (event.start, event.end, event.type))
    payload = {"events": [event.to_output() for event in ordered], "summary": summary, "answer": answer}
    return json.dumps(payload, ensure_ascii=False)


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_CHANNEL_RE = re.compile(r"<\|channel\>.*?<channel\|>", re.DOTALL)  # Gemma 4's thought channel
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _json_objects(text: str) -> list[str]:
    """Every balanced top-level {...} span in `text`, in order."""
    spans = []
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        end = None
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is None:
            break
        spans.append(text[start:end])
        start = text.find("{", end)
    return spans


def find_json_payload(text: str) -> dict[str, Any] | str:
    """The last parseable object holding `events`, else the first parseable object, else an error."""
    parsed = []
    for span in _json_objects(text):
        try:
            value = json.loads(span)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed.append(value)
    if not parsed:
        return "no JSON object in reply" if not _json_objects(text) else "invalid JSON"
    with_events = [value for value in parsed if "events" in value]
    return with_events[-1] if with_events else parsed[0]


@dataclass
class ParsedOutput:
    """A model reply after parsing; `errors` is empty only for a fully valid reply."""

    events: list[Event]
    summary: str | None
    answer: str | None
    errors: list[str]

    @property
    def valid(self) -> bool:
        return not self.errors


def parse_output(text: str) -> ParsedOutput:
    """Read the event log out of a model reply.

    Strips reasoning blocks, takes the last JSON object that holds `events` (code fences included),
    and keeps every event that validates; each problem is recorded in `errors` instead of raising.
    """
    cleaned = _THINK_RE.sub("", _CHANNEL_RE.sub("", text))
    fenced = _FENCE_RE.findall(cleaned)
    payload = find_json_payload("\n".join(fenced) if fenced else cleaned)
    if isinstance(payload, str):
        return ParsedOutput([], None, None, [payload])
    errors: list[str] = []
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        errors.append("`events` missing or not a list")
        raw_events = []
    events: list[Event] = []
    for index, raw in enumerate(raw_events):
        if not isinstance(raw, dict):
            errors.append(f"event {index} is not an object")
            continue
        try:
            events.append(
                Event(
                    type=str(raw.get("type")),
                    start=parse_clock(str(raw.get("start", ""))),
                    end=parse_clock(str(raw.get("end", raw.get("start", "")))),
                    actor=raw.get("actor"),
                    object=raw.get("object"),
                    zone=raw.get("zone"),
                    species=raw.get("species"),
                )
            )
        except ValueError as error:
            errors.append(f"event {index}: {error}")
    summary = payload.get("summary")
    if summary is not None and not isinstance(summary, str):
        errors.append("`summary` is not a string")
        summary = None
    answer = payload.get("answer")
    if answer is not None and not isinstance(answer, str):
        answer = json.dumps(answer)
    return ParsedOutput(events, summary, answer, errors)
