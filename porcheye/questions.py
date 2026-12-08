"""Questions about a clip whose answers are computed from its ground-truth events."""

from __future__ import annotations

import random
from collections.abc import Sequence

from porcheye.schema import Event, Question, format_clock

QUESTION_KINDS = ("yes_no", "count", "time", "text")


def _first(events: Sequence[Event], kind: str) -> Event | None:
    matching = sorted((event for event in events if event.type == kind), key=lambda event: event.start)
    return matching[0] if matching else None


def _count(events: Sequence[Event], kind: str) -> int:
    return sum(event.type == kind for event in events)


def _yes_no(text: str, event: Event | None) -> Question:
    if event is None:
        return Question(text, "yes_no", "No.", False)
    return Question(text, "yes_no", f"Yes, at {format_clock(event.start)}.", True)


def _when(text: str, event: Event | None, none_answer: str) -> Question:
    if event is None:
        return Question(text, "time", none_answer, None)
    return Question(text, "time", format_clock(event.start), event.start)


def candidate_questions(events: Sequence[Event], start: float, end: float, rng: random.Random) -> list[Question]:
    """Every question template, answered for this clip's events."""
    delivered = _first(events, "package_delivered")
    animal = _first(events, "animal_passes")
    after = start + (end - start) * rng.uniform(0.2, 0.8)
    later_arrival = next(
        (
            event
            for event in sorted(events, key=lambda e: e.start)
            if event.type == "person_arrives" and event.start >= after
        ),
        None,
    )
    still_there = _count(events, "package_delivered") > _count(events, "package_picked_up")
    questions = [
        _yes_no("Was a package delivered?", delivered),
        _when("When was the package delivered?", delivered, "No package was delivered."),
        _yes_no("Did the mail come?", _first(events, "mail_delivered")),
        _yes_no(f"Did anyone come to the door after {format_clock(after)}?", later_arrival),
        _yes_no("Did an animal pass by?", animal),
        Question(
            "How many people arrived?",
            "count",
            str(_count(events, "person_arrives")),
            _count(events, "person_arrives"),
        ),
        Question(
            "How many vehicles arrived?",
            "count",
            str(_count(events, "vehicle_arrives")),
            _count(events, "vehicle_arrives"),
        ),
        Question(
            "Is a package still waiting at the door at the end of the clip?",
            "yes_no",
            "Yes." if still_there else "No.",
            still_there,
        ),
    ]
    if animal is not None and animal.species:
        questions.append(Question("What animal passed by?", "text", animal.species, animal.species))
    return questions


def sample_questions(
    events: Sequence[Event], start: float, end: float, rng: random.Random, count: int
) -> list[Question]:
    """`count` distinct questions, mixing ones whose answer is positive and ones whose answer is no or zero."""
    pool = candidate_questions(events, start, end, rng)
    positive = [q for q in pool if q.value not in (False, None, 0)]
    negative = [q for q in pool if q.value in (False, None, 0)]
    rng.shuffle(positive)
    rng.shuffle(negative)
    picked: list[Question] = []
    while len(picked) < count and (positive or negative):
        source = positive if (positive and (len(picked) % 2 == 0 or not negative)) else negative
        picked.append(source.pop())
    return picked
