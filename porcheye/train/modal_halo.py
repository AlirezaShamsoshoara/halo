"""Train, merge and evaluate PorchEye models with Halo on Modal GPUs, from this checkout.

    modal run porcheye/train/modal_halo.py::train --config porcheye/recipes/sft-qwen3.5-9b-lora.yaml \
        --dataset <user>/porcheye-sft --run-name pw-qwen-smoke --gpu H100 --max-steps 20
    modal run porcheye/train/modal_halo.py::merge --run-name pw-qwen-s1 --hub-model-id <user>/porcheye-qwen3.5-9b
    modal run porcheye/train/modal_halo.py::evaluate --model Qwen/Qwen3.5-9B --dataset <user>/porcheye-eval --tag base-qwen

Training runs this checkout's Halo inside the public Halo 1.3.0 image (the competition branch's fixes
included); evaluation serves the model with Halo's vLLM image and runs `porcheye.eval.run` against it.
Needs Modal secrets `huggingface` (HF_TOKEN) and `wandb` (WANDB_API_KEY).
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

from porcheye import tracking
from porcheye.zoom import MAX_ZOOMS

REMOTE_REPO = "/repo"
# In a container this file sits at /root, outside the checkout, which is mounted at REMOTE_REPO.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REMOTE_REPO)
RUNS = Path("/mnt/halo")
IGNORE = [".git", "**/.git", "checkpoints", ".venvs", ".cache", "**/__pycache__", "**/*.log", "halo_runs"]
HALO_VERSION = "1.3.0"
MAX_FRAMES = 16  # keyframes per clip, the most any source plans
SECRETS = [modal.Secret.from_name("huggingface"), modal.Secret.from_name("wandb")]

app = modal.App("porcheye-halo")
runs = modal.Volume.from_name("porcheye-runs", create_if_missing=True, version=2)
data = modal.Volume.from_name("porcheye-data", create_if_missing=True, version=2)


def _train_image(arch: str) -> modal.Image:
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{arch}-{HALO_VERSION}")
        .entrypoint([])
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
        .env(
            {
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{RUNS}/hf",
                "HF_DATASETS_CACHE": f"{RUNS}/hf/datasets",
                "TMPDIR": f"{RUNS}/tmp",
                "HALO_DATA_ROOT": str(RUNS),
                "WANDB_PROJECT": "porcheye",
            }
        )
        .add_local_dir(REPO, REMOTE_REPO, ignore=IGNORE)
        .add_local_python_source("porcheye")
    )


hopper = _train_image("hopper")
blackwell = _train_image("blackwell")
vllm_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}")
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',  # Modal finds the image's Python as `python`
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' scipy wandb datasets",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{RUNS}/hf", "WANDB_PROJECT": "porcheye"})
    .add_local_dir(REPO, REMOTE_REPO, ignore=IGNORE)
    .add_local_python_source("porcheye")
)
VOLUMES = {str(RUNS): runs, "/data": data}


def _run_logged(command: list[str], log: Path) -> int:
    """Run `command` in the checkout with the checkout first on PYTHONPATH, so its Halo shadows the image's."""
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": f"{REMOTE_REPO}:{os.environ.get('PYTHONPATH', '')}"}
    with log.open("w") as handle:
        process = subprocess.Popen(
            command, cwd=REMOTE_REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
        return process.wait()


def _push(folder: Path, repo_id: str, ignore: list[str]) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - container-only

    api = HfApi()
    api.create_repo(repo_id, private=True, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(folder),
        ignore_patterns=ignore,
        commit_message="PorchEye, trained with Halo",
    )


SCRIPTS = {"sft": "scripts/training/sft.py", "grpo-offline": "scripts/training/grpo/offline.py"}


def _train(
    config: str, dataset: str, run_name: str, hub_model_id: str, max_steps: int, extra: list[str], script: str = "sft"
) -> int:
    for sub in ("hf/datasets", "tmp", "configs", "checkpoints", "logs"):
        (RUNS / sub).mkdir(parents=True, exist_ok=True)
    text = (Path(REMOTE_REPO) / config).read_text()
    if "PORCHEYE_DATASET" not in text:
        raise SystemExit(f"{config} has no PORCHEYE_DATASET placeholder to fill")
    resolved = RUNS / "configs" / f"{run_name}.yaml"
    resolved.write_text(text.replace("PORCHEYE_DATASET", dataset))
    output = RUNS / "checkpoints" / run_name
    command = [
        sys.executable,
        SCRIPTS[script],
        str(resolved),
        f"--output_dir={output}",
        f"--run_name={run_name}",
        *extra,
    ]
    if max_steps:
        command.append(f"--max_steps={max_steps}")
    started = time.time()
    code = _run_logged(command, RUNS / "logs" / f"{run_name}.log")
    (RUNS / "logs" / f"{run_name}.json").write_text(
        json.dumps({"returncode": code, "wall_s": time.time() - started, "command": command})
    )
    if code == 0 and hub_model_id:
        _push(output, hub_model_id, ignore=["checkpoint-*", "*.pt", "runs/*"])
    runs.commit()
    return code


@app.function(image=hopper, gpu="H100", volumes=VOLUMES, secrets=SECRETS, timeout=24 * 3600)
def train_h100(
    config: str,
    dataset: str,
    run_name: str,
    hub_model_id: str = "",
    max_steps: int = 0,
    extra: list[str] | None = None,
    script: str = "sft",
) -> int:
    return _train(config, dataset, run_name, hub_model_id, max_steps, extra or [], script)


@app.function(image=hopper, gpu="H200", volumes=VOLUMES, secrets=SECRETS, timeout=24 * 3600)
def train_h200(
    config: str,
    dataset: str,
    run_name: str,
    hub_model_id: str = "",
    max_steps: int = 0,
    extra: list[str] | None = None,
    script: str = "sft",
) -> int:
    return _train(config, dataset, run_name, hub_model_id, max_steps, extra or [], script)


@app.function(image=blackwell, gpu="B200", volumes=VOLUMES, secrets=SECRETS, timeout=24 * 3600)
def train_b200(
    config: str,
    dataset: str,
    run_name: str,
    hub_model_id: str = "",
    max_steps: int = 0,
    extra: list[str] | None = None,
    script: str = "sft",
) -> int:
    return _train(config, dataset, run_name, hub_model_id, max_steps, extra or [], script)


@app.function(image=hopper, cpu=16, memory=196_608, volumes=VOLUMES, secrets=SECRETS, timeout=6 * 3600)
def merge_run(run_name: str, hub_model_id: str = "", checkpoint: str = "") -> str:
    """Fold a run's LoRA adapter (its final one, or `checkpoint`, e.g. checkpoint-460) into the base it trained
    on, so vLLM serves the vision tower's adapters too. Writes merged/<run>[-<checkpoint>] on the runs volume."""
    runs.reload()
    adapter = RUNS / "checkpoints" / run_name / checkpoint if checkpoint else RUNS / "checkpoints" / run_name
    merged = RUNS / "merged" / (f"{run_name}-{checkpoint}" if checkpoint else run_name)
    command = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        f"--adapter_dir={adapter}",
        f"--output_dir={merged}",
    ]
    if _run_logged(command, RUNS / "logs" / f"{run_name}.merge.log") != 0:
        raise SystemExit(f"merge of {run_name} failed; see logs/{run_name}.merge.log on the porcheye-runs volume")
    if hub_model_id:
        _push(merged, hub_model_id, ignore=[])
    runs.commit()
    return str(merged)


def _serve(model: str, chat_template: str, max_model_len: int, gpus: int) -> subprocess.Popen:
    command = [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        "porcheye",
        "--port",
        "8000",
        "--max-model-len",
        str(max_model_len),
        "--limit-mm-per-prompt",
        json.dumps({"image": MAX_FRAMES + MAX_ZOOMS}),
        "--gpu-memory-utilization",
        "0.9",
        "--tensor-parallel-size",
        str(gpus),
    ]
    if chat_template:
        command += ["--chat-template", f"{REMOTE_REPO}/{chat_template}"]
    server = subprocess.Popen(command)
    deadline = time.time() + 1800
    while time.time() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"vLLM exited with {server.returncode} before it was healthy")
        try:
            with urllib.request.urlopen("http://localhost:8000/health", timeout=5) as response:
                if response.status == 200:
                    return server
        except OSError:
            time.sleep(5)
    server.kill()
    raise SystemExit("vLLM did not become healthy within 30 minutes")


@app.function(image=vllm_image, gpu="H100", volumes=VOLUMES, secrets=SECRETS, timeout=12 * 3600)
def evaluate_vllm(
    model: str,
    dataset: str,
    tag: str,
    split: str = "test",
    seeds: list[int] | None = None,
    chat_template: str = "",
    max_questions: int = 2,
    limit: int = 0,
    max_model_len: int = 32768,
) -> dict:
    """Serve `model` (a Hub id or a path on the runs volume) and score it with the eval command for each seed."""
    runs.reload()
    server = _serve(model, chat_template, max_model_len, gpus=1)
    out_dir = RUNS / "evals" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    try:
        for seed in seeds or [0, 1, 2]:
            out = out_dir / f"{split}-seed{seed}.json"
            command = [
                sys.executable,
                "-m",
                "porcheye.eval.run",
                "--backend",
                "vllm",
                "--model",
                "porcheye",
                "--dataset",
                dataset,
                "--split",
                split,
                "--seed",
                str(seed),
                "--max-questions",
                str(max_questions),
                "--workers",
                "32",
                "--wandb-run",
                f"{tag}-{split}-seed{seed}",
                "--out",
                str(out),
                "--predictions",
                str(out_dir / f"{split}-seed{seed}.predictions.jsonl"),
            ]
            if limit:
                command += ["--limit", str(limit)]
            if _run_logged(command, out_dir / f"{split}-seed{seed}.log") != 0:
                raise SystemExit(f"eval seed {seed} failed; see evals/{tag} on the porcheye-runs volume")
            reports[seed] = json.loads(out.read_text())
    finally:
        server.terminate()
        runs.commit()
    keys = (
        "event_f1",
        "event_precision",
        "event_recall",
        "false_alert_rate",
        "start_mae_s",
        "qa_accuracy",
        "json_valid_rate",
    )
    summary = {
        key: {"mean": statistics.mean(values), "std": statistics.pstdev(values)}
        for key in keys
        if (values := [r["overall"][key] for r in reports.values() if r["overall"][key] is not None])
    }
    summary["efficiency"] = {seed: r["efficiency"] for seed, r in reports.items()}
    (out_dir / f"{split}-summary.json").write_text(json.dumps(summary, indent=1))
    run = tracking.start_run(
        "eval-summary", f"{tag}-{split}", {"model": model, "dataset": dataset, "split": split, "seeds": list(reports)}
    )
    run.summary.update(tracking.flat_scalars({k: v for k, v in summary.items() if k != "efficiency"}))
    run.finish()
    runs.commit()
    return summary


def _parts(content: str | list[dict]) -> list[dict]:
    """A message's content as text and image parts, the one shape the GRPO dataset's prompt column holds."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [{"type": part["type"], "text": part.get("text")} for part in content]


@app.function(image=vllm_image, gpu="H100", volumes=VOLUMES, secrets=SECRETS, timeout=12 * 3600)
def sample_grpo(
    model: str,
    datasets: list[str],
    weights: list[float],
    groups: int,
    samples: int,
    temperature: float,
    question_share: float,
    repo: str,
    seed: int = 0,
    forced_zooms: int = 2,
    task: str = "log",
    after_zoom_samples: int = 0,
) -> dict:
    """Serve `model`, sample `samples` replies to `groups` training rows and push them as offline GRPO groups.

    With `task="find"` the rows are find-and-show requests from the porcheye-find train split, and
    `after_zoom_samples` adds after-zoom groups."""
    from datasets import Dataset, Features, Image, Sequence, Value  # noqa: PLC0415 - container-only

    from porcheye.dataset import load_clips  # noqa: PLC0415
    from porcheye.eval.backends import VLLMBackend  # noqa: PLC0415
    from porcheye.train.grpo_data import group_stats, sample_groups, select_find_rows, select_rows  # noqa: PLC0415

    runs.reload()
    data.reload()
    if task == "find":
        items = select_find_rows(load_clips("/data/datasets/porcheye-find", "train"), groups, seed)
    else:
        clips = {name: load_clips(f"/data/datasets/{name}", "train") for name in datasets}
        items = select_rows(clips, dict(zip(datasets, weights, strict=True)), groups, question_share, seed)
    crop_dir = Path("/data/crops") / repo.replace("/", "__")
    server = _serve(model, "", 32768, gpus=1)
    try:
        backend = VLLMBackend("http://localhost:8000/v1", "porcheye", temperature, 1.0, 768, workers=64)
        built = sample_groups(backend, items, samples, seed, MAX_ZOOMS, forced_zooms, after_zoom_samples, crop_dir)
    finally:
        server.terminate()
    stats = group_stats(built)
    part = {"type": Value("string"), "text": Value("string")}
    features = Features(
        {
            "id": Value("string"),
            "source": Value("string"),
            "task": Value("string"),
            "prompt": [{"role": Value("string"), "content": [part]}],
            "images": Sequence(Image()),
            "completions": [[{"role": Value("string"), "content": Value("string")}]],
            "rewards": Sequence(Value("float32")),
            "zooms": Sequence(Value("int32")),
        }
    )
    rows = [g | {"prompt": [{"role": m["role"], "content": _parts(m["content"])} for m in g["prompt"]]} for g in built]
    Dataset.from_list(rows, features=features).push_to_hub(repo, private=True, max_shard_size="500MB")
    run = tracking.start_run(
        "grpo-data",
        repo.split("/")[-1],
        {"model": model, "groups": groups, "samples": samples, "temperature": temperature},
    )
    run.summary.update(tracking.flat_scalars(stats))
    run.finish()
    return stats


@app.function(image=vllm_image, gpu="H100", volumes=VOLUMES, secrets=SECRETS, timeout=4 * 3600)
def general_check(model: str, tag: str, count: int = 300) -> dict:
    """MMStar and MMLU-Pro accuracy of `model` on a fixed draw, for the regression check."""
    from porcheye.eval.backends import VLLMBackend  # noqa: PLC0415 - container-only
    from porcheye.eval.general import run_general  # noqa: PLC0415

    runs.reload()
    server = _serve(model, "", 32768, gpus=1)
    try:
        report = run_general(VLLMBackend("http://localhost:8000/v1", "porcheye", 0.0, 1.0, 16, workers=32), count)
    finally:
        server.terminate()
    out = RUNS / "evals" / tag / "general.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    runs.commit()
    run = tracking.start_run("general-check", f"{tag}-general", {"model": model, "count": count})
    run.summary.update(tracking.flat_scalars(report))
    run.finish()
    return report


@app.function(image=hopper, gpu="H100", volumes=VOLUMES, secrets=SECRETS, timeout=6 * 3600)
def evaluate_in_halo_image(args: list[str], tag: str) -> dict:
    """The submission's eval command as the judges run it: transformers in the public Halo image, no server."""
    out = RUNS / "evals" / tag / "halo-image.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "porcheye.eval.run", "--backend", "transformers", *args, "--out", str(out)]
    started = time.time()
    if _run_logged(command, RUNS / "evals" / tag / "halo-image.log") != 0:
        raise SystemExit(f"the eval failed; see evals/{tag}/halo-image.log on the porcheye-runs volume")
    runs.commit()
    report = json.loads(out.read_text())
    return {
        "wall_s": round(time.time() - started),
        "overall": {k: v for k, v in report["overall"].items() if k != "per_type"},
    }


@app.function(image=vllm_image, gpu="H100", volumes=VOLUMES, secrets=SECRETS, timeout=8 * 3600)
def evaluate_find_vllm(
    model: str, dataset: str, tag: str, split: str, seeds: list[int], chat_template: str = ""
) -> dict:
    """Serve `model` and score it on the find-and-show set, one report per seed plus their mean."""
    runs.reload()
    server = _serve(model, chat_template, 32768, gpus=1)
    out_dir = RUNS / "evals" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    try:
        for seed in seeds:
            out = out_dir / f"find-{split}-seed{seed}.json"
            command = [
                sys.executable, "-m", "porcheye.eval.run", "--task", "find", "--backend", "vllm", "--model", "porcheye",
                "--dataset", dataset, "--split", split, "--seed", str(seed), "--workers", "32",
                "--wandb-run", f"{tag}-find-{split}-seed{seed}", "--out", str(out),
                "--predictions", str(out_dir / f"find-{split}-seed{seed}.predictions.jsonl"),
            ]  # fmt: skip
            if _run_logged(command, out_dir / f"find-{split}-seed{seed}.log") != 0:
                raise SystemExit(f"find eval seed {seed} failed; see evals/{tag} on the porcheye-runs volume")
            reports[seed] = json.loads(out.read_text())
    finally:
        server.terminate()
        runs.commit()
    summary = {}
    for group in ("overall", "small_targets", "large_targets"):
        for key in reports[seeds[0]][group]:
            values = [r[group][key] for r in reports.values() if r[group][key] is not None]
            if values and key != "rows":
                summary[f"{group}/{key}"] = {"mean": statistics.mean(values), "std": statistics.pstdev(values)}
    summary["rows"] = reports[seeds[0]]["overall"]["rows"]
    (out_dir / f"find-{split}-summary.json").write_text(json.dumps(summary, indent=1))
    runs.commit()
    return summary


API_SECRETS = [*SECRETS, modal.Secret.from_name("nebius"), modal.Secret.from_name("openrouter")]
API_BASES = {"nebius": "https://api.tokenfactory.nebius.com/v1", "openrouter": "https://openrouter.ai/api/v1"}
API_KEYS = {"nebius": "NEBIUS_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
HOSTED_MAX_FRAMES = 16 - MAX_ZOOMS  # Nebius takes at most 16 images per request
api_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pillow", "numpy", "scipy", "wandb", "huggingface_hub")
    .add_local_file(REPO / "porcheye" / "cards" / "model.md", "/root/model_card.md")
    .add_local_python_source("porcheye")
)


@app.function(image=api_image, volumes=VOLUMES, secrets=SECRETS, timeout=3 * 3600)
def push_model(merged: str, repo: str) -> str:
    """Upload a merged model from the runs volume to a private Hub repo, with porcheye/cards/model.md as its card."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - container-only

    runs.reload()
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=merged, commit_message="PorchEye, trained with Halo")
    card = Path(__file__).parent / "model_card.md"
    api.upload_file(path_or_fileobj=card.read_bytes(), path_in_repo="README.md", repo_id=repo)
    return f"https://huggingface.co/{repo}"


@app.function(image=api_image, volumes=VOLUMES, secrets=API_SECRETS, timeout=8 * 3600)
def evaluate_api(
    provider: str,
    model: str,
    dataset: str,
    tag: str,
    split: str,
    per_source: int,
    max_questions: int,
    workers: int,
    extra_body: str,
    max_new_tokens: int,
) -> dict:
    """Score a hosted model (Nebius Token Factory or OpenRouter) with the same eval command, one seed."""
    out_dir = RUNS / "evals" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "porcheye.eval.run",
        "--backend",
        "vllm",
        "--base-url",
        API_BASES[provider],
        "--api-key-env",
        API_KEYS[provider],
        "--model",
        model,
        "--dataset",
        dataset,
        "--split",
        split,
        "--seed",
        "0",
        "--max-questions",
        str(max_questions),
        "--workers",
        str(workers),
        "--wandb-run",
        f"{tag}-{split}",
        "--out",
        str(out_dir / f"{split}-seed0.json"),
        "--predictions",
        str(out_dir / f"{split}-seed0.predictions.jsonl"),
    ]
    if per_source:  # the comparison subset: clips that fit a 16-image request with their zoom crops
        command += ["--per-source", str(per_source), "--max-frames", str(HOSTED_MAX_FRAMES)]
    if extra_body:
        command += ["--extra-body", extra_body]
    command += ["--max-new-tokens", str(max_new_tokens)]
    code = subprocess.run(command, check=False).returncode
    runs.commit()
    if code != 0:
        raise SystemExit(f"the eval exited with {code}")
    return json.loads((out_dir / f"{split}-seed0.json").read_text())["overall"]


@app.function(image=api_image, volumes=VOLUMES, secrets=SECRETS, timeout=3600)
def rescore_run(
    tag: str, dataset: str, split: str, seed: int, per_source: int, max_frames: int, exclude_audit: bool = False
) -> dict:
    """The saved predictions of an eval run, scored again on a subset; `exclude_audit` drops the clips the
    ground-truth audit flagged."""
    from porcheye.data.audit import flagged_ids  # noqa: PLC0415 - only this function needs the audit
    from porcheye.eval.rescore import rescore  # noqa: PLC0415

    runs.reload()
    data.reload()
    predictions = RUNS / "evals" / tag / f"{split}-seed{seed}.predictions.jsonl"
    exclude = flagged_ids() if exclude_audit else frozenset()
    report = rescore(predictions, dataset, split, per_source or None, max_frames or None, exclude)
    return report | {"excluded_clips": len(exclude)}


@app.local_entrypoint()
def train(
    config: str,
    dataset: str,
    run_name: str,
    gpu: str = "H100",
    hub_model_id: str = "",
    max_steps: int = 0,
    script: str = "sft",
    overrides: str = "",
) -> None:
    """`overrides` are space-separated `--key=value` flags for the Halo script, e.g. the model to start from."""
    function = {"H100": train_h100, "H200": train_h200, "B200": train_b200}[gpu]
    code = function.remote(config, dataset, run_name, hub_model_id, max_steps, overrides.split(), script)
    if code != 0:
        raise SystemExit(f"training exited with {code}; the log is logs/{run_name}.log on the porcheye-runs volume")


@app.local_entrypoint()
def merge(run_name: str, hub_model_id: str = "", checkpoint: str = "") -> None:
    sys.stdout.write(merge_run.remote(run_name, hub_model_id, checkpoint) + "\n")


@app.local_entrypoint()
def evaluate(
    model: str,
    dataset: str,
    tag: str,
    split: str = "test",
    chat_template: str = "",
    limit: int = 0,
    seeds: str = "0,1,2",
) -> None:
    summary = evaluate_vllm.remote(
        model, dataset, tag, split, [int(s) for s in seeds.split(",")], chat_template, 2, limit
    )
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


@app.local_entrypoint()
def evaluate_hosted(
    provider: str,
    model: str,
    dataset: str,
    tag: str,
    split: str = "test",
    per_source: int = 80,
    max_questions: int = 0,
    workers: int = 4,
    extra_body: str = "",
    max_new_tokens: int = 768,
) -> None:
    overall = evaluate_api.remote(
        provider, model, dataset, tag, split, per_source, max_questions, workers, extra_body, max_new_tokens
    )
    sys.stdout.write(json.dumps({k: v for k, v in overall.items() if k != "per_type"}, indent=1) + "\n")


@app.local_entrypoint()
def rescore(
    tag: str,
    dataset: str,
    split: str = "test",
    seed: int = 0,
    per_source: int = 80,
    breakdown: bool = False,
    exclude_audit: bool = False,
) -> None:
    """The run's event-log scores on the hosted-comparison subset, or with `--per-source 0` on every clip;
    `--breakdown` adds per-source and per-template F1, false alerts and clip counts, and `--exclude-audit` leaves
    out the clips the ground-truth audit flagged."""
    max_frames = HOSTED_MAX_FRAMES if per_source else 0
    report = rescore_run.remote(tag, dataset, split, seed, per_source, max_frames, exclude_audit)
    sys.stdout.write(f"excluded clips: {report['excluded_clips']}\n")
    sys.stdout.write(json.dumps({k: v for k, v in report["overall"].items() if k != "per_type"}, indent=1) + "\n")
    if breakdown:
        for group in ("by_source", "by_template"):
            for name, r in report[group].items():
                sys.stdout.write(
                    f"{group} {name}: clips {r['clips']} F1 {r['event_f1']:.3f} false-alert {r['false_alert_rate']}\n"
                )


@app.local_entrypoint()
def grpo_data(
    model: str,
    datasets: str,
    weights: str,
    repo: str,
    groups: int = 1200,
    samples: int = 8,
    temperature: float = 1.0,
    question_share: float = 0.3,
    forced_zooms: int = 2,
    task: str = "log",
    after_zoom_samples: int = 0,
) -> None:
    names = [name.strip() for name in datasets.split(",") if name.strip()]
    shares = [float(value) for value in weights.split(",") if value.strip()]
    stats = sample_grpo.remote(
        model,
        names,
        shares,
        groups,
        samples,
        temperature,
        question_share,
        repo,
        0,
        forced_zooms,
        task,
        after_zoom_samples,
    )
    sys.stdout.write(json.dumps(stats, indent=1) + "\n")


@app.local_entrypoint()
def general(model: str, tag: str, count: int = 300) -> None:
    sys.stdout.write(json.dumps(general_check.remote(model, tag, count), indent=1) + "\n")


@app.local_entrypoint()
def evaluate_judges_way(tag: str, args: str) -> None:
    """`args` are the eval command's flags after `--backend transformers`, e.g. "--model ... --dataset ..."."""
    sys.stdout.write(json.dumps(evaluate_in_halo_image.remote(args.split(), tag), indent=1) + "\n")


@app.local_entrypoint()
def publish_model(merged: str, repo: str) -> None:
    sys.stdout.write(push_model.remote(merged, repo) + "\n")


@app.local_entrypoint()
def evaluate_find(
    model: str,
    tag: str,
    dataset: str = "Crashbandicoote2/porcheye-find",
    split: str = "test",
    seeds: str = "0",
    chat_template: str = "",
) -> None:
    summary = evaluate_find_vllm.remote(model, dataset, tag, split, [int(s) for s in seeds.split(",")], chat_template)
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")
