"""The PorchEye demo API on Modal: a vLLM server with the trained model behind one web endpoint.

    modal deploy porcheye/serve/modal_api.py
    POST <web url>/analyze  {"frames": [{"time": "HH:MM:SS", "image": "<base64 JPEG>"}], "question": "...", "model": "porcheye"}
    POST <web url>/analyze  {"frames": [...], "mode": "find", "request": "Show me the package.", "model": "porcheye"}

The reply carries the event log, the summary, the answer, every zoom the model asked for with its crop, and the
latency and tokens. In find mode the model sees 384 px overviews, zooms into the uploaded frames, and the reply
carries the answer and the evidence: the frame, the box and the crop of that box from the uploaded frame. `model` is "porcheye" or "base", served side by side for the comparison view. Requests need
the `x-demo-key` header to match the `porcheye-demo` secret's DEMO_KEY. Live requests are capped at PER_MINUTE
and PER_DAY across all visitors (429 past either), and the app scales to zero after two idle minutes.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

from porcheye.zoom import MAX_ZOOMS

MAX_FRAMES = 16
RUNS = Path("/mnt/halo")
MODELS = {"porcheye": "Crashbandicoote2/porcheye-qwen3.5-9b", "base": "Qwen/Qwen3.5-9B"}
PORTS = {"porcheye": 8000, "base": 8001}

PER_MINUTE = 10  # live requests across all visitors; the gallery's saved results need none
PER_DAY = 300

app = modal.App("porcheye-demo")
runs = modal.Volume.from_name("porcheye-runs", create_if_missing=True, version=2)
usage = modal.Dict.from_name("porcheye-demo-usage", create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' scipy fastapi",
    )
    .env({"HF_HOME": f"{RUNS}/hf"})
    .add_local_python_source("porcheye")
)


def _admit() -> bool:
    """Count one live request against the shared per-minute and per-day caps; False once either is spent."""
    now = time.gmtime()
    keys = (time.strftime("m-%Y%m%d%H%M", now), time.strftime("d-%Y%m%d", now))
    counts = [usage.get(key, 0) for key in keys]
    if counts[0] >= PER_MINUTE or counts[1] >= PER_DAY:
        return False
    for key, count in zip(keys, counts, strict=True):
        usage[key] = count + 1
    return True


@app.cls(
    image=image,
    gpu="H100",
    volumes={str(RUNS): runs},
    secrets=[modal.Secret.from_name("porcheye-demo"), modal.Secret.from_name("huggingface")],
    scaledown_window=120,
    timeout=900,
    max_containers=1,  # one H100; requests made while it starts wait for it rather than starting more
)
@modal.concurrent(max_inputs=8)
class Demo:
    @modal.enter()
    def start(self) -> None:
        """Start the two vLLM servers one after the other: each sizes its cache from the memory free when it
        starts, so two starting at once both claim the same memory and the second fails. Each takes at most 32
        sequences, since its share of the GPU holds too few Mamba cache blocks for vLLM's default of 1024."""
        self.servers = []
        for name, path in MODELS.items():
            command = [
                "vllm", "serve", path, "--served-model-name", name, "--port", str(PORTS[name]),
                "--max-model-len", "32768", "--gpu-memory-utilization", "0.42", "--max-num-seqs", "32",
                "--limit-mm-per-prompt", json.dumps({"image": MAX_FRAMES + MAX_ZOOMS}),
            ]  # fmt: skip
            server = subprocess.Popen(command)
            self.servers.append(server)
            deadline = time.time() + 1200
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM for {name} exited with {server.returncode}")
                try:
                    with urllib.request.urlopen(f"http://localhost:{PORTS[name]}/health", timeout=5):
                        break
                except OSError:
                    if time.time() > deadline:
                        raise RuntimeError(f"vLLM for {name} did not start") from None
                    time.sleep(3)

    @modal.asgi_app()
    def web(self):  # noqa: ANN201 - a FastAPI app, which only the container imports
        from fastapi import FastAPI, Header, HTTPException  # noqa: PLC0415 - container-only

        api = FastAPI(docs_url=None, redoc_url=None)

        @api.post("/analyze")
        def analyze(body: dict, x_demo_key: str = Header(default="")) -> dict:
            if x_demo_key != os.environ["DEMO_KEY"]:
                raise HTTPException(status_code=401, detail="bad demo key")
            if not _admit():
                raise HTTPException(status_code=429, detail="the live demo is busy; try again in a minute")
            try:
                return self.analyze(body)
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from None

        return api

    def analyze(self, body: dict) -> dict:
        """One clip through the zoom loop; raises ValueError on a request the demo does not take."""
        from PIL import Image  # noqa: PLC0415

        from porcheye.eval.backends import Conversation, VLLMBackend  # noqa: PLC0415
        from porcheye.eval.run import run_conversations  # noqa: PLC0415
        from porcheye.records import user_content  # noqa: PLC0415
        from porcheye.schema import Clip, Frame, parse_clock, parse_output  # noqa: PLC0415
        from porcheye.zoom import parse_zoom  # noqa: PLC0415

        model = body.get("model", "porcheye")
        frames = sorted(body.get("frames") or [], key=lambda f: parse_clock(f["time"]))
        if model not in MODELS or not 2 <= len(frames) <= MAX_FRAMES:
            raise ValueError(f"model must be one of {sorted(MODELS)}, with 2 to {MAX_FRAMES} frames")
        images = [Image.open(io.BytesIO(base64.b64decode(f["image"]))).convert("RGB") for f in frames]
        if body.get("mode") == "find":
            return self.find(model, frames, images, (body.get("request") or "").strip())
        clip = Clip(
            "demo",
            "upload",
            "demo",
            "test",
            [Frame(parse_clock(f["time"]), f"frame{i}") for i, f in enumerate(frames)],
            [],
        )
        question = (body.get("question") or "").strip() or None
        row = {"id": "demo", "question": question}
        conversation = Conversation(
            row, clip, [{"role": "user", "content": user_content(clip.frames, question)}], images
        )
        backend = VLLMBackend(f"http://localhost:{PORTS[model]}/v1", model, 0.0, 1.0, 768, workers=1)
        started = time.perf_counter()
        run_conversations(backend, [conversation], seed=0, max_zooms=MAX_ZOOMS)
        zooms = []
        for turn, crop in zip(conversation.turns[:-1], conversation.images[len(frames) :], strict=False):
            request = parse_zoom(turn.text)
            buffer = io.BytesIO()
            crop.save(buffer, format="JPEG", quality=88)
            zooms.append(
                {"time": request.time, "box": list(request.box), "crop": base64.b64encode(buffer.getvalue()).decode()}
            )
        parsed = parse_output(conversation.turns[-1].text)
        return {
            "model": model,
            "events": [event.to_output() for event in parsed.events],
            "summary": parsed.summary,
            "answer": parsed.answer,
            "zooms": zooms,
            "valid": parsed.valid,
            "errors": parsed.errors,
            "latency_s": round(time.perf_counter() - started, 2),
            "completion_tokens": sum(t.completion_tokens or 0 for t in conversation.turns),
        }

    def find(self, model: str, frames: list[dict], images: list, request: str) -> dict:
        """One find-and-show request through the zoom loop; raises ValueError without a request."""
        from porcheye.eval.backends import Conversation, VLLMBackend  # noqa: PLC0415
        from porcheye.eval.run import run_conversations  # noqa: PLC0415
        from porcheye.find import OVERVIEW_SIDE, find_rows, parse_find  # noqa: PLC0415
        from porcheye.schema import Clip, Frame, Question, format_clock, parse_clock  # noqa: PLC0415
        from porcheye.zoom import crop, parse_zoom  # noqa: PLC0415

        if not request:
            raise ValueError("find mode needs a request, such as 'Show me the package.'")
        times = [parse_clock(f["time"]) for f in frames]
        clip = Clip(
            "demo", "upload", "demo", "test", [Frame(t, f"frame{i}") for i, t in enumerate(times)], [],
            [Question(request, "locate", "", {})],
        )  # fmt: skip
        row = find_rows(clip)[0]
        overviews = []
        for full in images:
            small = full.copy()
            small.thumbnail((OVERVIEW_SIDE, OVERVIEW_SIDE))
            overviews.append(small)
        conversation = Conversation(row, clip, [dict(m) for m in row["messages"]], overviews, sources=images)
        backend = VLLMBackend(f"http://localhost:{PORTS[model]}/v1", model, 0.0, 1.0, 768, workers=1)
        started = time.perf_counter()
        run_conversations(backend, [conversation], seed=0, max_zooms=MAX_ZOOMS)

        def jpeg(picture) -> str:  # noqa: ANN001 - a PIL image
            buffer = io.BytesIO()
            picture.save(buffer, format="JPEG", quality=88)
            return base64.b64encode(buffer.getvalue()).decode()

        zooms = []
        for turn, cut in zip(conversation.turns[:-1], conversation.images[len(frames) :], strict=False):
            asked = parse_zoom(turn.text)
            zooms.append({"time": asked.time, "box": list(asked.box), "crop": jpeg(cut)})
        found = parse_find(conversation.turns[-1].text)
        evidence = None
        stamps = [format_clock(t) for t in times]
        if found["box"] is not None and found["time"] in stamps:
            index = stamps.index(found["time"])
            evidence = {
                "time": found["time"],
                "box": found["box"],
                "crop": jpeg(crop(images[index], tuple(found["box"]))),
            }
        return {
            "model": model,
            "mode": "find",
            "answer": found["answer"],
            "evidence": evidence,
            "zooms": zooms,
            "valid": found["valid"],
            "latency_s": round(time.perf_counter() - started, 2),
            "completion_tokens": sum(t.completion_tokens or 0 for t in conversation.turns),
        }
