"""Checking a rendered frame with a vision model on OpenRouter: does it show what the plan says, and only that?"""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

from porcheye.schema import find_json_payload

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_JUDGE = "google/gemini-2.5-flash"


@dataclass(frozen=True)
class Verdict:
    ok: bool
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    raw: str


def judge_prompt(expected: Sequence[str]) -> str:
    listed = "\n".join(f"- {item}" for item in expected) or "- nothing: the porch and yard are empty"
    return (
        "This is a frame from a home security camera. It should show exactly these people, animals, vehicles "
        f"and packages, and no others:\n{listed}\n\n"
        'Reply with one JSON object: {"missing": [expected items you cannot see], '
        '"unexpected": [people, animals, vehicles or packages you see that are not listed], '
        '"photorealistic": true or false}. Ignore the house, plants, furniture, weather and cars parked along the street.'
    )


def parse_verdict(text: str) -> Verdict:
    payload = find_json_payload(text)
    if isinstance(payload, str):
        return Verdict(False, (), (), text)
    missing = tuple(str(item) for item in payload.get("missing") or [])
    unexpected = tuple(str(item) for item in payload.get("unexpected") or [])
    realistic = payload.get("photorealistic", True) is not False
    return Verdict(realistic and not missing and not unexpected, missing, unexpected, text)


def judge_image(
    jpeg: bytes,
    expected: Sequence[str],
    model: str = DEFAULT_JUDGE,
    api_key: str | None = None,
    timeout_s: float = 120,
) -> Verdict:
    """One judge call; needs OPENROUTER_API_KEY unless `api_key` is given."""
    key = api_key or os.environ["OPENROUTER_API_KEY"]
    body = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()},
                    },
                    {"type": "text", "text": judge_prompt(expected)},
                ],
            }
        ],
    }
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Title": "porcheye-synth-verify",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        payload = json.load(response)
    return parse_verdict(payload["choices"][0]["message"]["content"] or "")
