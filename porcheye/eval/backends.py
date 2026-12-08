"""Generation backends for the eval: transformers in the Halo image, a vLLM server, or fixed baselines."""

from __future__ import annotations

import base64
import json
import time
import urllib.request
import zlib
from dataclasses import dataclass
from typing import Any, Protocol

from porcheye.records import summarize
from porcheye.schema import Clip, target_json


@dataclass
class Generation:
    text: str
    completion_tokens: int | None
    latency_s: float


def row_seed(seed: int, row_id: str) -> int:
    """A per-row seed that does not depend on row order or batch composition."""
    return zlib.crc32(f"{seed}:{row_id}".encode()) & 0x7FFFFFFF


class Backend(Protocol):
    def generate(self, row: dict[str, Any], clip: Clip, seed: int) -> Generation: ...


def _question(row: dict[str, Any], clip: Clip):
    return next((q for q in clip.questions if q.text == row["question"]), None)


class GoldBackend:
    """Replies with the ground truth: an upper bound and a check of the scoring path."""

    def generate(self, row: dict[str, Any], clip: Clip, seed: int) -> Generation:
        question = _question(row, clip)
        return Generation(
            target_json(clip.events, summarize(clip.events), question.answer if question else None), None, 0.0
        )


class EmptyBackend:
    """Always reports that nothing happened: the floor for recall and the ceiling for false alerts."""

    def generate(self, row: dict[str, Any], clip: Clip, seed: int) -> Generation:
        return Generation(target_json([], "Nothing happened.", "No." if row["question"] else None), None, 0.0)


class TransformersBackend:
    """Runs a Hub or local checkpoint with transformers on the local GPU."""

    def __init__(
        self,
        model: str,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        adapter: str | None = None,
        chat_template: str | None = None,
    ) -> None:
        import torch  # noqa: PLC0415 - heavy, only for this backend
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(adapter or model)
        if chat_template:
            with open(chat_template, encoding="utf-8") as handle:
                self.processor.chat_template = handle.read()
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map="auto")
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.temperature, self.top_p, self.max_new_tokens = temperature, top_p, max_new_tokens

    def generate_batch(self, rows: list[dict[str, Any]], seed: int) -> list[Generation]:
        """Generate for several rows in one padded batch; the batch shares one seed, set from its first row."""
        from PIL import Image  # noqa: PLC0415

        texts = [
            self.processor.apply_chat_template(
                row["messages"], add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
            for row in rows
        ]
        images = [[Image.open(path).convert("RGB") for path in row["images"]] for row in rows]
        self.processor.tokenizer.padding_side = "left"
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.model.device)
        self._torch.manual_seed(row_seed(seed, rows[0]["id"]))
        started = time.perf_counter()
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                top_p=self.top_p if self.temperature > 0 else None,
            )
        elapsed = (time.perf_counter() - started) / len(rows)
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        pad = self.processor.tokenizer.pad_token_id
        replies = []
        for tokens in new_tokens:
            count = int((tokens != pad).sum()) if pad is not None else int(tokens.shape[0])
            replies.append(Generation(self.processor.decode(tokens, skip_special_tokens=True), count, elapsed))
        return replies

    def generate(self, row: dict[str, Any], clip: Clip, seed: int) -> Generation:
        from PIL import Image  # noqa: PLC0415

        images = [Image.open(path).convert("RGB") for path in row["images"]]
        text = self.processor.apply_chat_template(
            row["messages"], add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        inputs = self.processor(text=[text], images=[images], return_tensors="pt").to(self.model.device)
        self._torch.manual_seed(row_seed(seed, row["id"]))
        started = time.perf_counter()
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                top_p=self.top_p if self.temperature > 0 else None,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        reply = self.processor.decode(new_tokens, skip_special_tokens=True)
        return Generation(reply, int(new_tokens.shape[0]), time.perf_counter() - started)


class VLLMBackend:
    """Calls a running vLLM (or any OpenAI-compatible) server; images go as JPEG data URIs."""

    def __init__(
        self, base_url: str, model: str, temperature: float, top_p: float, max_new_tokens: int, timeout_s: float = 300
    ) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model, self.temperature, self.top_p, self.max_new_tokens, self.timeout_s = (
            model,
            temperature,
            top_p,
            max_new_tokens,
            timeout_s,
        )

    @staticmethod
    def _content(row: dict[str, Any]) -> list[dict[str, Any]]:
        images = iter(row["images"])
        parts = []
        for part in row["messages"][0]["content"]:
            if part["type"] == "image":
                with open(next(images), "rb") as handle:
                    encoded = base64.b64encode(handle.read()).decode()
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
            else:
                parts.append({"type": "text", "text": part["text"]})
        return parts

    def generate(self, row: dict[str, Any], clip: Clip, seed: int) -> Generation:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": self._content(row)}],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "seed": row_seed(seed, row["id"]),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            payload = json.load(response)
        usage = payload.get("usage") or {}
        return Generation(
            payload["choices"][0]["message"]["content"] or "",
            usage.get("completion_tokens"),
            time.perf_counter() - started,
        )
