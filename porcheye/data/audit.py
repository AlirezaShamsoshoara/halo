"""An independent check of the eval set's ground truth: a vision model compares each clip's keyframes with its log.

    modal run porcheye/data/audit.py --dataset Crashbandicoote2/porcheye-eval --splits test,val

The judge (GLM-5.4 on Nebius Token Factory, not one of the compared models) lists logged events the frames do not
show, events the frames show that the log leaves out, and frames that are visibly broken. Verdicts go to
/data/reports/audit-<model>.jsonl; a clip with any finding is flagged, and `rescore --exclude-audit` drops them.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from porcheye.schema import Clip, find_json_payload, format_clock

JUDGE = "zai-org/GLM-5.4"
NEBIUS = "https://api.tokenfactory.nebius.com/v1"
DATA = Path("/data")
REPORT = DATA / "reports" / f"audit-{JUDGE.replace('/', '_')}.jsonl"
AUDITED_SOURCES = ("synthetic", "meva", "cct")

app = modal.App("porcheye-audit")
volume = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pillow", "numpy", "huggingface_hub")
    .add_local_python_source("porcheye")
)


def _event_line(index: int, event) -> str:
    when = (
        format_clock(event.start)
        if event.end == event.start
        else f"{format_clock(event.start)} to {format_clock(event.end)}"
    )
    fields = ", ".join(f"{k} {getattr(event, k)}" for k in ("actor", "object", "zone", "species") if getattr(event, k))
    return f"{index}. {when} {event.type}" + (f" ({fields})" if fields else "")


def audit_prompt(clip: Clip) -> str:
    events = sorted(clip.events, key=lambda e: e.start)
    log = "\n".join(_event_line(i + 1, e) for i, e in enumerate(events)) or "(no events: nothing happened)"
    return (
        "The images above are keyframes from one fixed home or security camera, each preceded by its time. "
        "Someone wrote this event log for them:\n"
        f"{log}\n\n"
        "Check the log against the images. Event types: person_arrives, person_leaves, package_delivered, "
        "package_picked_up, mail_delivered, vehicle_arrives, vehicle_leaves, animal_passes. People, vehicles and "
        "animals only passing on the street or public sidewalk are not events. An arrival is timed at the first frame "
        "that shows the person or vehicle, a departure at the last; small timing differences of a frame or two are "
        "fine. Judge only what is visible; do not penalise an event you simply cannot rule out.\n"
        'Reply with one JSON object: {"unsupported": [numbers of logged events that the frames clearly contradict '
        'or do not show at all], "wrong_details": [numbers of logged events whose type, species or object is clearly '
        'wrong], "missed": [short descriptions of clearly visible events the log leaves out], "broken_frames": '
        "[times of frames that are visibly broken: melted or duplicated people, objects that change identity between "
        'frames, impossible geometry], "notes": "one sentence"}'
    )


def parse_audit(text: str) -> dict:
    payload = find_json_payload(text)
    if isinstance(payload, str):
        return {"parsed": False, "flagged": False, "raw": text[-500:]}
    findings = {
        key: list(payload.get(key) or []) for key in ("unsupported", "wrong_details", "missed", "broken_frames")
    }
    return {"parsed": True, "flagged": any(findings.values()), **findings, "notes": str(payload.get("notes") or "")}


@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("nebius"), modal.Secret.from_name("huggingface")],
    timeout=8 * 3600,
)
def run(dataset: str, splits: list[str], per_source: int, workers: int) -> dict:
    import os  # noqa: PLC0415 - the key is read in the container only

    from PIL import Image  # noqa: PLC0415

    from porcheye.dataset import load_clips  # noqa: PLC0415
    from porcheye.eval.backends import Conversation, VLLMBackend  # noqa: PLC0415
    from porcheye.eval.run import per_source_sample  # noqa: PLC0415

    volume.reload()
    done = {}
    if REPORT.exists():
        done = {
            r["id"]: r for r in map(json.loads, REPORT.read_text().splitlines()) if r.get("parsed")
        }  # retry unparsed
    # The judge reasons before it answers; a reply cut short of its JSON comes back empty, so leave it room.
    backend = VLLMBackend(
        NEBIUS, JUDGE, 0.0, 1.0, 12000, workers=1, timeout_s=900, api_key=os.environ["NEBIUS_API_KEY"]
    )
    todo = []
    for split in splits:
        clips = [clip for clip in load_clips(dataset, split) if clip.source in AUDITED_SOURCES]
        if per_source:  # a pilot: a fixed draw per source
            clips = per_source_sample(clips, per_source)
        todo += [clip for clip in clips if clip.id not in done]

    def judge(clip: Clip) -> dict:
        frames = sorted(clip.frames, key=lambda f: f.time)
        parts = []
        for frame in frames:
            parts += [{"type": "text", "text": f"[{format_clock(frame.time)}]"}, {"type": "image"}]
        parts.append({"type": "text", "text": audit_prompt(clip)})
        images = [Image.open(frame.image).convert("RGB") for frame in frames]
        conversation = Conversation({"id": clip.id}, clip, [{"role": "user", "content": parts}], images)
        reply = backend.generate(conversation, seed=0)
        return {"id": clip.id, "split": clip.split, "source": clip.source, **parse_audit(reply.text)}

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool, REPORT.open("a") as out:
        for index, result in enumerate(pool.map(judge, todo)):
            out.write(json.dumps(result) + "\n")
            if index % 25 == 24:
                out.flush()
                volume.commit()
    volume.commit()
    latest: dict[str, dict] = {}
    for row in map(json.loads, REPORT.read_text().splitlines()):
        if row.get("parsed") or row["id"] not in latest:
            latest[row["id"]] = row
    rows = list(latest.values())
    summary: dict = {}
    for row in rows:
        key = f"{row['split']}/{row['source']}"
        entry = summary.setdefault(key, {"clips": 0, "flagged": 0, "unparsed": 0})
        entry["clips"] += 1
        entry["flagged"] += bool(row.get("flagged"))
        entry["unparsed"] += not row.get("parsed")
    return summary


@app.local_entrypoint()
def main(dataset: str, splits: str = "test,val", per_source: int = 0, workers: int = 6) -> None:
    sys.stdout.write(json.dumps(run.remote(dataset, splits.split(","), per_source, workers), indent=1) + "\n")


def flagged_ids(report: Path = REPORT) -> frozenset[str]:
    """Clips the audit flagged, by their latest parsed verdict."""
    latest: dict[str, dict] = {}
    for row in map(json.loads, report.read_text().splitlines()):
        if row.get("parsed"):
            latest[row["id"]] = row
    return frozenset(clip_id for clip_id, row in latest.items() if row["flagged"])
