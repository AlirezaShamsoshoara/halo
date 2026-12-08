"""Ground-truth events from what each keyframe shows, by the timing rules the instruction states."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from porcheye.schema import Event

PRESENCE_KINDS = ("person", "package", "vehicle", "animal", "street")


@dataclass(frozen=True)
class Presence:
    """One thing visible from `start` to `end` seconds since midnight.

    `looks` is its appearance over time as (from time, description) pairs, for the renderer.
    A package's `actor` is who left it and `taken_by` who took it; `street` things are distractors.
    """

    entity: str
    kind: str
    start: float
    end: float
    looks: tuple[tuple[float, str], ...]
    actor: str | None = None
    object: str | None = None
    zone: str | None = None
    species: str | None = None
    taken_by: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in PRESENCE_KINDS:
            raise ValueError(f"unknown presence kind {self.kind!r}")
        if self.end < self.start:
            raise ValueError(f"{self.entity} ends before it starts")
        if not self.looks or self.looks[0][0] > self.start:
            raise ValueError(f"{self.entity} needs a look from its start")

    def visible(self, time: float) -> bool:
        return self.start <= time <= self.end

    def look(self, time: float) -> str:
        return [description for since, description in self.looks if since <= time][-1]


def frame_states(presences: Sequence[Presence], times: Sequence[float]) -> list[tuple[str, ...]]:
    """What each frame shows: the sorted descriptions of everything visible then."""
    return [tuple(sorted(p.look(t) for p in presences if p.visible(t))) for t in times]


def anchor_times(presences: Sequence[Presence], start: float, end: float) -> list[float]:
    """Moments a keyframe must catch: just after each presence and look begins, just before it ends,
    and just after a package is taken, so that every event is visible and timed."""
    anchors = []
    for p in presences:
        if p.kind == "street":
            continue
        lead = min(2.0, (p.end - p.start) / 4)
        anchors.extend((p.start + lead, p.end - lead))
        anchors.extend(since + lead for since, _ in p.looks[1:])
        if p.kind == "package" and p.end < end:
            anchors.append(p.end + 2.0)
    return [t for t in anchors if start <= t <= end]


def derive_events(presences: Sequence[Presence], times: Sequence[float]) -> list[Event]:
    """Events a viewer of these keyframes can see, timed as the instruction says.

    Something already visible in the first frame did not arrive, and something still visible in the
    last frame did not leave; a presence no frame shows yields nothing.
    """
    times = sorted(times)
    events: list[Event] = []
    for p in presences:
        shown = [t for t in times if p.visible(t)]
        if not shown or p.kind == "street":
            continue
        first, last = shown[0], shown[-1]
        at_start, at_end = p.visible(times[0]), p.visible(times[-1])
        if p.kind == "person":
            if not at_start:
                events.append(Event("person_arrives", first, first, actor=p.actor, zone=p.zone))
                if p.actor == "mail_carrier":
                    events.append(
                        Event("mail_delivered", first, first, actor=p.actor, object="envelope", zone="mailbox")
                    )
            if not at_end:
                events.append(Event("person_leaves", last, last, actor=p.actor, zone=p.zone))
        elif p.kind == "vehicle":
            if not at_start:
                events.append(Event("vehicle_arrives", first, first, actor="vehicle", zone=p.zone))
            if not at_end:
                events.append(Event("vehicle_leaves", last, last, actor="vehicle", zone=p.zone))
        elif p.kind == "package":
            if not at_start:
                events.append(Event("package_delivered", first, first, actor=p.actor, object=p.object, zone=p.zone))
            if not at_end:
                gone = next(t for t in times if t > last)
                events.append(Event("package_picked_up", gone, gone, actor=p.taken_by, object=p.object, zone=p.zone))
        elif p.kind == "animal":
            events.append(Event("animal_passes", first, last, actor="animal", zone=p.zone, species=p.species))
    return sorted(events, key=lambda event: (event.start, event.type))
