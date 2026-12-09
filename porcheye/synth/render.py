"""Render synthetic doorstep clips on Modal and write them as a PorchEye dataset on a Modal Volume.

    modal run porcheye/synth/render.py --scenes 4 --clips-per-scene 5 --seed 0 --run dev

Phases: base scenes (Qwen-Image, GPU), state edits per scene (Qwen-Image-Edit, GPU), a check of every
rendered state by a vision model on OpenRouter (CPU), then frame composition (CPU). Every phase skips
work whose output is already on the volume, so a rerun resumes. The pipeline runs in a Modal container too: the
machine that runs `modal run` only submits it and prints the counts.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path

import modal

from porcheye import tracking
from porcheye.dataset import write_splits
from porcheye.schema import Clip
from porcheye.synth.scenarios import ClipPlan, edit_plan, make_plans
from porcheye.synth.verify import DEFAULT_JUDGE

T2I_MODEL = "Qwen/Qwen-Image"
EDIT_MODEL = "Qwen/Qwen-Image-Edit-2511"
EDIT_LORA = ("lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors")
EDIT_STEPS = 8  # the step count the Lightning adapter was distilled for
# The scheduler the Lightning adapters were distilled with (lightx2v's model card).
LIGHTNING_SCHEDULER = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}
# The empty base scene: diffusion prompts draw what they name, so what must be absent goes here, not in the prompt.
NEGATIVE = (
    "person, people, animal, dog, cat, bird, package, cardboard box, parcel, delivery, bag, car in the driveway, "
    "security camera, text, watermark, timestamp, cartoon, illustration, painting, blurry, deformed"
)
WIDTH, HEIGHT = 1024, 768
DATA = Path("/data")

app = modal.App("porcheye-synth")
volume = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name(
    "porcheye-hf", create_if_missing=True, version=2
)  # never reloaded: open cache logs block a reload
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "torchvision",  # Qwen-Image-Edit's processor loads the Qwen2-VL video processor, which needs it
        "diffusers>=0.36",
        "peft",
        "transformers",
        "accelerate",
        "safetensors",
        "pillow",
        "numpy",
        "scipy",
        "huggingface_hub[hf_transfer]",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf"})
    .add_local_python_source("porcheye")
)
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pillow", "numpy", "scipy", "wandb")
    .add_local_python_source("porcheye")
)


def state_key(state: tuple[str, ...]) -> str:
    return hashlib.sha1("\n".join(state).encode()).hexdigest()[:16] if state else "base"


def _scene_dir(run: str, scene_id: str) -> Path:
    return DATA / "synth" / run / "scenes" / scene_id


@app.cls(
    gpu="H100",
    image=gpu_image,
    volumes={"/data": volume, "/hf": hf_cache},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=4 * 3600,
    max_containers=4,
)
class BaseRenderer:
    @modal.enter()
    def load(self) -> None:
        import torch  # noqa: PLC0415 - container-only
        from diffusers import QwenImagePipeline  # noqa: PLC0415

        self.torch = torch
        self.pipe = QwenImagePipeline.from_pretrained(T2I_MODEL, torch_dtype=torch.bfloat16).to("cuda")

    @modal.method()
    def render(self, job: dict) -> str:
        out = _scene_dir(job["run"], job["scene_id"]) / "base.png"
        if out.exists():
            return str(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        generator = self.torch.Generator(device="cuda").manual_seed(job["seed"])
        image = self.pipe(
            prompt=job["prompt"],
            negative_prompt=NEGATIVE,
            width=WIDTH,
            height=HEIGHT,
            num_inference_steps=job["steps"],
            true_cfg_scale=4.0,
            generator=generator,
        ).images[0]
        image.save(out)
        volume.commit()
        return str(out)


@app.cls(
    gpu="H100",
    image=gpu_image,
    volumes={"/data": volume, "/hf": hf_cache},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=6 * 3600,
    max_containers=8,
)
class EditRenderer:
    @modal.enter()
    def load(self) -> None:
        import torch  # noqa: PLC0415 - container-only
        from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline  # noqa: PLC0415

        self.torch = torch
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(LIGHTNING_SCHEDULER)
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            EDIT_MODEL, scheduler=scheduler, torch_dtype=torch.bfloat16
        )
        self.pipe.load_lora_weights(EDIT_LORA[0], weight_name=EDIT_LORA[1])
        self.pipe.fuse_lora()
        self.pipe.to("cuda")

    @modal.method()
    def render_scene(self, job: dict) -> int:
        """Render a scene's states in order; each edit starts from its parent's rendered image."""
        from PIL import Image  # noqa: PLC0415

        volume.reload()
        scene_dir = _scene_dir(job["run"], job["scene_id"])
        (scene_dir / "states").mkdir(parents=True, exist_ok=True)
        base = Image.open(scene_dir / "base.png").convert("RGB")
        rendered = 0
        for step in job["edits"]:
            out = scene_dir / "states" / f"{step['key']}.png"
            if out.exists():
                continue
            parent_path = (
                scene_dir / "base.png" if step["parent"] == "base" else scene_dir / "states" / f"{step['parent']}.png"
            )
            generator = self.torch.Generator(device="cuda").manual_seed(job["seed"] + rendered)
            image = self.pipe(
                image=[Image.open(parent_path).convert("RGB")],
                prompt=step["instruction"],
                negative_prompt=" ",
                num_inference_steps=EDIT_STEPS,
                true_cfg_scale=1.0,
                guidance_scale=1.0,
                generator=generator,
            ).images[0]
            image.resize(base.size).save(out)
            (scene_dir / "states" / f"{step['key']}.json").write_text(json.dumps(step["state"]))
            rendered += 1
        volume.commit()
        return rendered


@app.function(
    image=cpu_image,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("openrouter")],
    timeout=4 * 3600,
    max_containers=2,  # the judge's rate limit, not CPU, sets the pace
)
def verify_scene(job: dict) -> dict[str, dict]:
    """Judge every rendered state (and the empty base) of a scene; verdicts are cached next to the images."""
    from PIL import Image  # noqa: PLC0415

    from porcheye.keyframes import to_jpeg  # noqa: PLC0415
    from porcheye.synth.verify import JUDGE_REVISION, judge_image  # noqa: PLC0415

    volume.reload()
    scene_dir = _scene_dir(job["run"], job["scene_id"])
    cache = scene_dir / f"verdicts-r{JUDGE_REVISION}-{job['judge_model'].replace('/', '_')}.json"
    verdicts = json.loads(cache.read_text()) if cache.exists() else {}
    for key, state in job["states"]:
        if key in verdicts:
            continue
        path = scene_dir / "base.png" if key == "base" else scene_dir / "states" / f"{key}.png"
        if not path.exists():
            continue  # its edit failed; compose skips the clips that need it
        verdict = judge_image(to_jpeg(Image.open(path), max_side=768), state, model=job["judge_model"])
        verdicts[key] = asdict(verdict)
        cache.write_text(json.dumps(verdicts, indent=1))
        volume.commit()
    return {key: verdicts[key] for key, _ in job["states"] if key in verdicts}


@app.function(image=cpu_image, volumes={"/data": volume}, timeout=3600, max_containers=16)
def compose_scene(job: dict) -> list[dict]:
    """Turn a scene's plans into JPEG keyframes and clip records, skipping clips that use a rejected state."""
    from PIL import Image  # noqa: PLC0415

    from porcheye.keyframes import to_jpeg  # noqa: PLC0415
    from porcheye.schema import Clip, Event, Frame, Question  # noqa: PLC0415
    from porcheye.synth.boxes import diff_box, moved_objects, state_objects  # noqa: PLC0415
    from porcheye.synth.photometric import infrared, jitter  # noqa: PLC0415

    volume.reload()
    scene_dir = _scene_dir(job["run"], job["scene_id"])
    root = DATA / "datasets" / job["dataset"]
    rejected = set(job["rejected"])

    def rendered(key: str) -> Path:
        return scene_dir / "base.png" if key == "base" else scene_dir / "states" / f"{key}.png"

    parents: dict[tuple[str, ...], tuple[str, ...]] = {(): ()}
    boxes: dict[tuple[str, ...], list[int] | None] = {}
    key_of = {tuple(step["state"]): step["key"] for step in job["edits"]}
    moved: set[str] = set()  # states whose edit redrew what it should have kept, and every state built on them
    for step in job["edits"]:
        state, parent = tuple(step["state"]), next((s for s, k in key_of.items() if k == step["parent"]), ())
        parents[state] = parent
        if step["parent"] in moved:
            moved.add(step["key"])
        elif step["key"] not in rejected and rendered(step["key"]).exists():
            with Image.open(rendered(step["key"])) as edited, Image.open(rendered(step["parent"])) as before:
                boxes[state] = diff_box(edited, before)
                kept = [obj for obj in state_objects(parent, parents, boxes) if obj["label"] in state]
                if moved_objects(edited, before, kept):
                    moved.add(step["key"])
    rejected |= moved
    clips = []
    for plan in job["plans"]:
        if rejected & set(plan["state_keys"]):
            continue
        rng = random.Random(plan["photometric_seed"])
        frames = []
        for index, (time, key, state) in enumerate(
            zip(plan["times"], plan["state_keys"], plan["states"], strict=True)
        ):
            image = Image.open(scene_dir / "base.png" if key == "base" else scene_dir / "states" / f"{key}.png")
            image = jitter(image, rng)
            if plan["night"]:
                image = infrared(image, rng)
            relative = f"{plan['split']}/frames/{plan['id']}/{index:03d}.jpg"
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_bytes(to_jpeg(image, max_side=768, quality=rng.randint(72, 90)))
            frames.append(Frame(time, relative, state_objects(tuple(state), parents, boxes)))
        clip = Clip(
            plan["id"],
            "synthetic",
            plan["scene_id"],
            plan["split"],
            frames,
            [Event(**event) for event in plan["events"]],
            [Question(**question) for question in plan["questions"]],
            {"template": plan["template"], "night": plan["night"], "generator_seed": job["seed"], "run": job["run"]},
        )
        clips.append(clip.to_json())
    volume.commit()
    return clips


def _plan_job(plan: ClipPlan) -> dict:
    return {
        "id": plan.id,
        "split": plan.split,
        "template": plan.template,
        "scene_id": plan.scene.id,
        "night": plan.scene.night,
        "times": plan.times,
        "state_keys": [state_key(state) for state in plan.states],
        "states": [list(state) for state in plan.states],
        "events": [asdict(event) for event in plan.events],
        "questions": [asdict(question) for question in plan.questions],
        "photometric_seed": plan.photometric_seed,
    }


@app.function(image=cpu_image, volumes={"/data": volume}, secrets=[modal.Secret.from_name("wandb")], timeout=24 * 3600)
def render_dataset(
    scenes: int, clips_per_scene: int, seed: int, run: str, steps: int, judge_model: str, verify: bool, dataset: str
) -> dict:
    """Plan, render, check and compose a synthetic dataset on Modal; returns counts only."""
    plans = make_plans(scenes, clips_per_scene, seed)
    by_scene: dict[str, list[ClipPlan]] = {}
    for plan in plans:
        by_scene.setdefault(plan.scene.id, []).append(plan)
    scenes_by_id = {plan.scene.id: plan.scene for plan in plans}

    volume.reload()
    base_jobs = [
        {"run": run, "scene_id": sid, "prompt": scene.prompt(), "seed": seed * 100_003 + index, "steps": steps}
        for index, (sid, scene) in enumerate(sorted(scenes_by_id.items()))
    ]
    missing_bases = [job for job in base_jobs if not (_scene_dir(run, job["scene_id"]) / "base.png").exists()]
    if missing_bases:
        list(BaseRenderer().render.map(missing_bases))
    failed_bases: list[str] = []
    if verify:  # an empty base that is not empty spoils every frame of its scene: drop it before any edit
        base_checks = [
            {"run": run, "scene_id": sid, "judge_model": judge_model, "states": [("base", [])]} for sid in by_scene
        ]
        for sid, verdicts in zip(
            sorted(by_scene), verify_scene.map(sorted(base_checks, key=lambda j: j["scene_id"])), strict=True
        ):
            if not verdicts.get("base", {}).get("ok"):
                failed_bases.append(sid)
        for sid in failed_bases:
            del by_scene[sid]
    edit_jobs = []
    for sid, scene_plans in sorted(by_scene.items()):
        steps_ = edit_plan([state for plan in scene_plans for state in plan.states])
        edit_jobs.append(
            {
                "run": run,
                "scene_id": sid,
                "seed": seed,
                "steps": steps,
                "edits": [
                    {
                        "key": state_key(step.state),
                        "parent": state_key(step.parent),
                        "instruction": step.instruction,
                        "state": list(step.state),
                    }
                    for step in steps_
                ],
            }
        )
    volume.reload()
    pending = [
        job
        for job in edit_jobs
        if any(
            not (_scene_dir(run, job["scene_id"]) / "states" / f"{edit['key']}.png").exists() for edit in job["edits"]
        )
    ]
    rendered = sum(EditRenderer().render_scene.map(pending)) if pending else 0

    rejected: dict[str, list[str]] = {sid: [] for sid in by_scene}
    judged: list[list] = []
    if verify:
        verify_jobs = [
            {
                "run": run,
                "scene_id": sid,
                "judge_model": judge_model,
                "states": [("base", [])] + [(step["key"], step["state"]) for step in job["edits"]],
            }
            for sid, job in zip(sorted(by_scene), edit_jobs, strict=True)
        ]
        for sid, job, verdicts in zip(sorted(by_scene), verify_jobs, verify_scene.map(verify_jobs), strict=True):
            rejected[sid] = [key for key, verdict in verdicts.items() if not verdict["ok"]]
            states = dict(job["states"])
            judged.extend(
                [
                    sid,
                    key,
                    " + ".join(states[key]) or "(empty)",
                    v["ok"],
                    "; ".join(v["missing"]),
                    "; ".join(v.get("misplaced", [])),
                    "; ".join(v["unexpected"]),
                ]
                for key, v in verdicts.items()
            )

    name = dataset or f"synth-{run}"
    compose_jobs = [
        {
            "run": run,
            "dataset": name,
            "scene_id": sid,
            "seed": seed,
            "rejected": rejected[sid],
            "plans": [_plan_job(plan) for plan in scene_plans],
            "edits": edits["edits"],
        }
        for (sid, scene_plans), edits in zip(sorted(by_scene.items()), edit_jobs, strict=True)
    ]
    clips = [clip for batch in compose_scene.map(compose_jobs) for clip in batch]
    final = [Clip.from_json(clip) for clip in clips]
    counts = write_splits(final, DATA / "datasets" / name)
    volume.commit()
    summary = {
        "dataset": f"/data/datasets/{name}",
        "clips": counts,
        "dropped_clips": len(plans) - len(clips),
        "scenes": len(scenes_by_id),
        "scenes_whose_empty_base_failed": len(failed_bases),
        "edits_rendered": rendered,
        "states_judged": len(judged),
        "rejected_states": sum(len(keys) for keys in rejected.values()),
    }
    volume.reload()  # frames were written and committed by other containers
    tracking.log_dataset("data-synth", name, summary, final, DATA / "datasets" / name)
    if judged:
        run = tracking.start_run("data-synth-judge", name, {"judge_model": judge_model})
        columns = ["scene", "state", "should show", "ok", "missing", "misplaced", "unexpected"]
        tracking.table(run, "verdicts", columns, judged)
        run.finish()
    return summary | {"failed_bases": failed_bases}


@app.local_entrypoint()
def main(
    scenes: int = 4,
    clips_per_scene: int = 5,
    seed: int = 0,
    run: str = "dev",
    steps: int = 30,
    judge_model: str = DEFAULT_JUDGE,
    verify: bool = True,
    dataset: str = "",
) -> None:
    summary = render_dataset.remote(scenes, clips_per_scene, seed, run, steps, judge_model, verify, dataset)
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")
