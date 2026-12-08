"""Seeded doorstep scenarios: a scene, who and what shows up when, the keyframes and their ground truth.

Everything here is pure Python and deterministic for a seed, so the judges can draw fresh clips with
a new seed; `render.py` turns the plans into images on Modal.
"""

from __future__ import annotations

import random
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from porcheye.keyframes import select_anchor_times
from porcheye.questions import sample_questions
from porcheye.schema import Event, Question
from porcheye.timeline import Presence, anchor_times, derive_events, frame_states

STYLES = (
    "craftsman bungalow",
    "red brick colonial house",
    "modern stucco house",
    "suburban ranch house",
    "townhouse with a stoop",
    "farmhouse with a wooden porch",
    "apartment entrance with a glass door",
    "cottage with a picket fence",
    "two-story house with a covered porch",
    "desert adobe house",
)
CAMERAS = {
    "doorbell": "seen from a video doorbell beside the front door, a wide-angle fisheye view out over the porch, steps and walkway",
    "corner": "seen from a security camera mounted high on a porch corner, looking down at the front door, doormat and steps",
    "garage": "seen from a camera above the garage, looking down the driveway toward the walkway and the porch",
}
TIMES_OF_DAY = {"morning": (7, 10), "midday": (11, 13), "afternoon": (14, 17), "dusk": (17, 19), "night": (21, 23)}
WEATHER = ("clear", "overcast", "light rain", "fresh snow on the ground")
DAY_ANIMALS = ("dog", "cat", "deer", "squirrel")
NIGHT_ANIMALS = ("raccoon", "fox", "cat", "deer", "opossum")
SPLITS = ("train", "val", "test")
_LIGHT = {
    "morning": "in the morning",
    "midday": "at midday",
    "afternoon": "in the afternoon",
    "dusk": "at dusk",
    "night": "at night, lit only by the porch light",
}


def scene_split(scene_id: str) -> str:
    """test for 20% of scenes, val for 10%, train for the rest, fixed by the scene id."""
    bucket = zlib.crc32(scene_id.encode()) % 10
    return "test" if bucket < 2 else "val" if bucket == 2 else "train"


@dataclass(frozen=True)
class Scene:
    id: str
    style: str
    camera: str
    time_of_day: str
    weather: str
    mailbox: bool
    driveway: bool

    @property
    def night(self) -> bool:
        return self.time_of_day == "night"

    @property
    def split(self) -> str:
        return scene_split(self.id)

    def prompt(self) -> str:
        light = _LIGHT[self.time_of_day]
        extras = []
        if self.mailbox:
            extras.append("a mailbox by the walkway")
        if self.driveway:
            extras.append("a driveway beside the walkway")
        props = f" The view includes {' and '.join(extras)}." if extras else ""
        return (
            f"A realistic home security camera photo of the front porch of a {self.style}, {CAMERAS[self.camera]}, "
            f"{light}, {self.weather}.{props} The porch and yard are empty: no people, animals, vehicles or packages. "
            "Natural colors, slight lens distortion, the modest sharpness of a consumer camera, no text or timestamp overlay."
        )


def make_scene(index: int, seed: int) -> Scene:
    rng = random.Random(f"scene:{seed}:{index}")
    camera = rng.choice(sorted(CAMERAS))
    return Scene(
        id=f"s{seed}-{index:04d}",
        style=rng.choice(STYLES),
        camera=camera,
        time_of_day=rng.choices(sorted(TIMES_OF_DAY), weights=[3, 3, 3, 2, 2])[0],
        weather=rng.choices(WEATHER, weights=[5, 3, 2, 1])[0],
        mailbox=rng.random() < 0.6,
        driveway=camera == "garage" or rng.random() < 0.5,
    )


Template = Callable[[random.Random, Scene, float, float], list[Presence]]


def _after(rng: random.Random, t: float, low: float, high: float) -> float:
    return t + rng.uniform(low, high)


def _delivery(
    rng: random.Random, t0: float, duration: float, clip_end: float, key: str = "1", at: float | None = None
) -> list[Presence]:
    """A courier arriving within the first part of [t0, t0 + duration] and a box that stays past `clip_end`."""
    arrive = at if at is not None else t0 + duration * rng.uniform(0.1, 0.35)
    drop = _after(rng, arrive, 8, 25)
    leave = _after(rng, drop, 5, 20)
    courier = Presence(
        f"courier{key}",
        "person",
        arrive,
        leave,
        (
            (arrive, "a delivery courier in a uniform walking up to the front door carrying a cardboard box"),
            (drop, "a delivery courier in a uniform turning to walk away from the front door"),
        ),
        actor="courier",
        zone="front_door",
    )
    box = Presence(
        f"box{key}",
        "package",
        drop,
        clip_end + 60,
        ((drop, f"a cardboard box on the doormat{'' if key == '1' else ' next to another box'}"),),
        actor="courier",
        object="box",
        zone="front_door",
    )
    return [courier, box]


def _pickup(
    rng: random.Random, t0: float, duration: float, box_since: float | None, box_key: str = "1"
) -> list[Presence]:
    open_at = (
        t0 + duration * rng.uniform(0.5, 0.7) if box_since is not None else t0 + duration * rng.uniform(0.25, 0.5)
    )
    take = _after(rng, open_at, 5, 15)
    inside = _after(rng, take, 3, 10)
    resident = Presence(
        "resident",
        "person",
        open_at,
        inside,
        ((open_at, "a person opening the front door"), (take, "a person in the doorway holding a cardboard box")),
        actor="resident",
        zone="front_door",
    )
    since = box_since if box_since is not None else t0 - 60
    box = Presence(
        f"box{box_key}",
        "package",
        since,
        take,
        ((since, "a cardboard box on the doormat"),),
        actor="courier",
        object="box",
        zone="front_door",
        taken_by="resident",
    )
    return [resident, box]


def delivery_drop(rng, scene, t0, duration):
    return _delivery(rng, t0, duration, t0 + duration)


def pickup_waiting(rng, scene, t0, duration):
    return _pickup(rng, t0, duration, None)


def delivery_then_pickup(rng, scene, t0, duration):
    courier, box = _delivery(rng, t0, duration, t0 + duration)
    resident, taken = _pickup(rng, t0, duration, box.start)
    if resident.start <= courier.end:
        shift = courier.end + 10 - resident.start
        resident = Presence(
            resident.entity,
            "person",
            resident.start + shift,
            resident.end + shift,
            tuple((since + shift, look) for since, look in resident.looks),
            actor="resident",
            zone="front_door",
        )
        taken = Presence(
            taken.entity,
            "package",
            taken.start,
            taken.end + shift,
            taken.looks,
            actor="courier",
            object="box",
            zone="front_door",
            taken_by="resident",
        )
    return [courier, taken, resident]


def visitor(rng, scene, t0, duration):
    arrive = t0 + duration * rng.uniform(0.1, 0.5)
    wait = _after(rng, arrive, 4, 8)
    leave = _after(rng, wait, 15, 60)
    zone = rng.choice(("front_door", "porch"))
    return [
        Presence(
            "visitor",
            "person",
            arrive,
            leave,
            (
                (arrive, "a person in casual clothes walking up the steps toward the front door"),
                (wait, "a person in casual clothes standing at the front door, waiting"),
            ),
            actor="person",
            zone=zone,
        )
    ]


def mail(rng, scene, t0, duration):
    arrive = t0 + duration * rng.uniform(0.1, 0.6)
    leave = _after(rng, arrive, 8, 20)
    return [
        Presence(
            "mail_carrier",
            "person",
            arrive,
            leave,
            ((arrive, "a mail carrier in a uniform putting letters into the mailbox"),),
            actor="mail_carrier",
            zone="mailbox",
        )
    ]


def vehicle_visit(rng, scene, t0, duration):
    arrive = t0 + duration * rng.uniform(0.05, 0.3)
    parked = _after(rng, arrive, 4, 8)
    out = _after(rng, parked, 3, 8)
    back = _after(rng, out, 20, 60)
    leave = _after(rng, back, 5, 15)
    stays = rng.random() < 0.4
    car = Presence(
        "car",
        "vehicle",
        arrive,
        t0 + duration + 60 if stays else leave,
        ((arrive, "a car pulling into the driveway"), (parked, "a car parked in the driveway")),
        zone="driveway",
    )
    driver = Presence(
        "driver",
        "person",
        out,
        t0 + duration + 60 if stays else back,
        ((out, "a person walking from the driveway toward the front door"),),
        actor="person",
        zone="driveway",
    )
    return [car, driver]


def animal(rng, scene, t0, duration):
    species = rng.choice(NIGHT_ANIMALS if scene.night else DAY_ANIMALS)
    zone = rng.choice(("yard", "porch", "steps") + (("driveway",) if scene.driveway else ()))
    arrive = t0 + duration * rng.uniform(0.1, 0.7)
    leave = _after(rng, arrive, 4, 40)
    where = {
        "yard": "crossing the front yard",
        "porch": "walking across the porch",
        "steps": "sniffing around the porch steps",
        "driveway": "crossing the driveway",
    }[zone]
    return [
        Presence(species, "animal", arrive, leave, ((arrive, f"a {species} {where}"),), zone=zone, species=species)
    ]


def quiet(rng, scene, t0, duration):
    return []


def two_deliveries(rng, scene, t0, duration):
    first = _delivery(rng, t0, duration * 0.4, t0 + duration)
    second = _delivery(rng, t0, duration, t0 + duration, key="2", at=first[0].end + duration * rng.uniform(0.1, 0.2))
    return first + second


def delivery_and_animal(rng, scene, t0, duration):
    presences = _delivery(rng, t0, duration * 0.4, t0 + duration)
    critter = animal(rng, scene, presences[0].end + 10, duration * 0.3)
    return presences + critter


def visitor_then_mail(rng, scene, t0, duration):
    first = visitor(rng, scene, t0, duration * 0.4)
    return first + (mail(rng, scene, first[0].end + 10, duration * 0.4) if scene.mailbox else [])


TRAIN_TEMPLATES: dict[str, tuple[Template, float]] = {
    "delivery_drop": (delivery_drop, 3.0),
    "pickup_waiting": (pickup_waiting, 1.5),
    "delivery_then_pickup": (delivery_then_pickup, 1.5),
    "visitor": (visitor, 1.5),
    "mail": (mail, 1.5),
    "vehicle_visit": (vehicle_visit, 1.5),
    "animal": (animal, 2.5),
    "quiet": (quiet, 3.0),
}
HELDOUT_TEMPLATES: dict[str, tuple[Template, float]] = {
    "two_deliveries": (two_deliveries, 1.0),
    "delivery_and_animal": (delivery_and_animal, 1.0),
    "visitor_then_mail": (visitor_then_mail, 1.0),
}
_NEEDS = {"mail": "mailbox", "vehicle_visit": "driveway", "visitor_then_mail": "mailbox"}

STREET_LOOKS = (
    "a person walking past on the sidewalk in the background",
    "a car driving past on the street in the background",
    "a person walking a dog along the sidewalk in the background",
)


def _street(rng: random.Random, t0: float, duration: float) -> list[Presence]:
    out = []
    for index in range(rng.choice((0, 0, 1, 1, 2))):
        start = t0 + duration * rng.uniform(0.0, 0.9)
        out.append(
            Presence(
                f"street{index}", "street", start, _after(rng, start, 4, 12), ((start, rng.choice(STREET_LOOKS)),)
            )
        )
    return out


@dataclass
class ClipPlan:
    """A synthetic clip before rendering: what each keyframe must show, and its ground truth."""

    id: str
    scene: Scene
    template: str
    split: str
    times: list[float]
    states: list[tuple[str, ...]]
    events: list[Event]
    questions: list[Question] = field(default_factory=list)
    photometric_seed: int = 0


def make_plan(scene: Scene, index: int, seed: int, heldout: bool = False) -> ClipPlan:
    """One clip in `scene`; `heldout` draws from the templates training never sees."""
    rng = random.Random(f"clip:{seed}:{scene.id}:{index}")
    templates = {
        name: spec
        for name, spec in (HELDOUT_TEMPLATES if heldout else TRAIN_TEMPLATES).items()
        if not _NEEDS.get(name) or getattr(scene, _NEEDS[name])
    }
    names = sorted(templates)
    name = rng.choices(names, weights=[templates[n][1] for n in names])[0]
    low, high = TIMES_OF_DAY[scene.time_of_day]
    t0 = float(rng.randrange(low * 3600, high * 3600))
    duration = rng.uniform(240, 480) if heldout else rng.uniform(90, 480)
    presences = templates[name][0](rng, scene, t0, duration) + _street(rng, t0, duration)
    count = rng.choice((8, 12, 16))
    anchors = [t0, t0 + duration, *anchor_times(presences, t0, t0 + duration)]
    times = select_anchor_times(t0, t0 + duration, anchors, count, min_gap=3.0)
    events = derive_events(presences, times)
    questions = sample_questions(events, times[0], times[-1], rng, count=2)
    return ClipPlan(
        f"{scene.id}-c{index:03d}{'-h' if heldout else ''}",
        scene,
        name,
        scene.split,
        times,
        frame_states(presences, times),
        events,
        questions,
        rng.randrange(2**31),
    )


def make_plans(scenes: int, clips_per_scene: int, seed: int, heldout_share: float = 0.3) -> list[ClipPlan]:
    """Plans for `scenes` scenes; test scenes also get held-out-template clips."""
    plans = []
    for scene_index in range(scenes):
        scene = make_scene(scene_index, seed)
        for clip_index in range(clips_per_scene):
            heldout = (
                scene.split == "test" and random.Random(f"h:{seed}:{scene.id}:{clip_index}").random() < heldout_share
            )
            plans.append(make_plan(scene, clip_index, seed, heldout))
    return plans


@dataclass(frozen=True)
class EditStep:
    """Render `state` by editing the image of `parent` (the empty tuple is the base scene)."""

    state: tuple[str, ...]
    parent: tuple[str, ...]
    instruction: str


def edit_instruction(added: Sequence[str]) -> str:
    return (
        "Edit this home security camera image. Add " + "; add ".join(added) + ". "
        "Keep the camera angle, framing, lighting, weather, house and everything else exactly the same."
    )


def edit_plan(states: Sequence[tuple[str, ...]]) -> list[EditStep]:
    """One edit per distinct state, each built on the largest distinct state it contains.

    Building on a contained state keeps shared things (the same box, the same car) identical across
    the frames that show them.
    """
    distinct = sorted({state for state in states if state}, key=lambda state: (len(state), state))
    done: list[tuple[str, ...]] = [()]
    steps = []
    for state in distinct:
        parent = max((d for d in done if set(d) < set(state)), key=lambda d: (len(d), d))
        added = [item for item in state if item not in parent]
        steps.append(EditStep(state, parent, edit_instruction(added)))
        done.append(state)
    return steps
