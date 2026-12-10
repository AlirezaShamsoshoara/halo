"""Generation backends for the eval: transformers in the Halo image, a vLLM server, or fixed baselines.

Every backend answers a batch of open conversations, each a message list whose image placeholders pair in order
with its PIL images.
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from PIL import Image

from porcheye.records import summarize
from porcheye.schema import Clip, target_json

RETRIES = 8


@dataclass
class Generation:
    text: str
    completion_tokens: int | None
    latency_s: float


@dataclass
class Conversation:
    """One eval row being answered: its turns so far and the images they show. `sources`, when set, holds one
    image per keyframe that zoom crops are cut from (a higher-resolution copy); otherwise crops come from `images`."""

    row: dict[str, Any]
    clip: Clip
    messages: list[dict[str, Any]]
    images: list[Image.Image]
    turns: list[Generation] = field(default_factory=list)
    sources: list[Image.Image] | None = None


def row_seed(seed: int, key: str) -> int:
    """A per-request seed that does not depend on request order or batch composition."""
    return zlib.crc32(f"{seed}:{key}".encode()) & 0x7FFFFFFF


class Backend(Protocol):
    def generate_many(self, conversations: list[Conversation], seed: int) -> list[Generation]: ...


def _question(conversation: Conversation):
    return next((q for q in conversation.clip.questions if q.text == conversation.row["question"]), None)


class GoldBackend:
    """Replies with the ground truth: an upper bound and a check of the scoring path."""

    def generate_many(self, conversations: list[Conversation], seed: int) -> list[Generation]:
        out = []
        for conversation in conversations:
            question = _question(conversation)
            events = conversation.clip.events
            out.append(
                Generation(target_json(events, summarize(events), question.answer if question else None), None, 0.0)
            )
        return out


class EmptyBackend:
    """Always reports that nothing happened: the floor for recall and the ceiling for false alerts."""

    def generate_many(self, conversations: list[Conversation], seed: int) -> list[Generation]:
        return [
            Generation(target_json([], "Nothing happened.", "No." if c.row["question"] else None), None, 0.0)
            for c in conversations
        ]


class TransformersBackend:
    """Runs a Hub or local checkpoint with transformers on the local GPU, `batch_size` conversations at a time."""

    def __init__(
        self,
        model: str,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        adapter: str | None = None,
        chat_template: str | None = None,
        batch_size: int = 8,
    ) -> None:
        import torch  # noqa: PLC0415 - heavy, only for this backend
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(adapter or model)
        if chat_template:
            with open(chat_template, encoding="utf-8") as handle:
                self.processor.chat_template = handle.read()
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map="auto")
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.temperature, self.top_p, self.max_new_tokens, self.batch_size = (
            temperature,
            top_p,
            max_new_tokens,
            batch_size,
        )

    def generate_many(self, conversations: list[Conversation], seed: int) -> list[Generation]:
        out = []
        for start in range(0, len(conversations), self.batch_size):
            out.extend(self._batch(conversations[start : start + self.batch_size], seed))
        return out

    def _batch(self, conversations: list[Conversation], seed: int) -> list[Generation]:
        texts = [
            self.processor.apply_chat_template(
                c.messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
            for c in conversations
        ]
        inputs = self.processor(
            text=texts, images=[c.images for c in conversations], return_tensors="pt", padding=True
        )
        inputs = inputs.to(self.model.device)
        first = conversations[0]
        self._torch.manual_seed(row_seed(seed, f"{first.row['id']}:{len(first.turns)}"))
        started = time.perf_counter()
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                top_p=self.top_p if self.temperature > 0 else None,
            )
        elapsed = (time.perf_counter() - started) / len(conversations)
        pad = self.processor.tokenizer.pad_token_id
        replies = []
        for tokens in output[:, inputs["input_ids"].shape[1] :]:
            count = int((tokens != pad).sum()) if pad is not None else int(tokens.shape[0])
            replies.append(Generation(self.processor.decode(tokens, skip_special_tokens=True), count, elapsed))
        return replies


def _data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def wire_messages(messages: list[dict[str, Any]], images: list[Image.Image]) -> list[dict[str, Any]]:
    """The conversation in OpenAI chat form, each image placeholder replaced by its picture as a data URI."""
    pictures = iter(images)
    out = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image":
                    parts.append({"type": "image_url", "image_url": {"url": _data_uri(next(pictures))}})
                else:
                    parts.append({"type": "text", "text": part["text"]})
            content = parts
        out.append({"role": message["role"], "content": content})
    return out


class VLLMBackend:
    """Calls a running vLLM server, or a hosted OpenAI-compatible API when `api_key` is set, with `workers`
    requests in flight. `base_url` ends before `/chat/completions`, as OpenAI clients take it."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        workers: int = 32,
        timeout_s: float = 300,
        api_key: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.extra_body = extra_body or {}
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.hosted = api_key is not None
        self.model, self.temperature, self.top_p, self.max_new_tokens = model, temperature, top_p, max_new_tokens
        self.workers, self.timeout_s = workers, timeout_s

    def generate_many(self, conversations: list[Conversation], seed: int) -> list[Generation]:
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            return list(pool.map(lambda c: self.generate(c, seed), conversations))

    def generate(self, conversation: Conversation, seed: int) -> Generation:
        body = {
            "model": self.model,
            "messages": wire_messages(conversation.messages, conversation.images),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "seed": row_seed(seed, f"{conversation.row['id']}:{len(conversation.turns)}"),
        }
        if not self.hosted:
            body["chat_template_kwargs"] = {"enable_thinking": False}  # a vLLM extension that hosted APIs may refuse
        body |= self.extra_body
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=self.headers)
        started = time.perf_counter()
        for attempt in range(RETRIES + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    payload = json.load(response)
                break
            except urllib.error.HTTPError as error:  # hosted APIs rate-limit and shed load; a client error is final
                if error.code not in (429, 500, 502, 503, 504, 529) or attempt == RETRIES:
                    raise RuntimeError(f"{self.url} answered {error.code}: {error.read()[:300]!r}") from None
                time.sleep(float(error.headers.get("Retry-After") or 0) or 5 * (attempt + 1))
        usage = payload.get("usage") or {}
        text = payload["choices"][0]["message"]["content"] or ""
        return Generation(text, usage.get("completion_tokens"), time.perf_counter() - started)
