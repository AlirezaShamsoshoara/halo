"""Checking a rendered frame with a vision model on OpenRouter: does it show what the plan says, and only that?"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

from porcheye.schema import find_json_payload

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_JUDGE = "google/gemini-3.8-flash"
RATE_LIMIT_RETRIES = 8  # new OpenRouter accounts get 20 requests a minute per model
JUDGE_REVISION = 4  # bump when the prompt or the verdict changes, so cached verdicts are not reused


@dataclass(frozen=True)
class Verdict:
    ok: bool
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    raw: str
    misplaced: tuple[str, ...] = ()


def judge_prompt(expected: Sequence[str]) -> str:
    listed = "\n".join(f"- {item}" for item in expected) or "- nothing: the porch and yard are empty"
    return (
        "This is a frame from a home security camera. It should show exactly these people, animals, vehicles "
        f"and packages, and no others:\n{listed}\n\n"
        "Match items by what they are, not by exact wording or exact spot: a box by the steps still counts as "
        "a box on the doormat, and what a listed person holds or carries is part of that person. Location "
        "matters in one way only: whether an item is on the property (porch, "
        "steps, walkway, yard, driveway) or out on the street or public sidewalk.\n"
        'Reply with one JSON object: {"missing": [expected items you cannot see], '
        '"misplaced": [expected items on the property that the list puts on the street or sidewalk, or the reverse], '
        '"unexpected": [people, animals, vehicles or packages you see that are not listed], '
        '"photorealistic": true or false}. Ignore the house, plants, furniture, weather and cars parked along the street.'
    )


def parse_verdict(text: str) -> Verdict:
    payload = find_json_payload(text)
    if isinstance(payload, str):
        return Verdict(False, (), (), text)
    missing = tuple(str(item) for item in payload.get("missing") or [])
    misplaced = tuple(str(item) for item in payload.get("misplaced") or [])
    unexpected = tuple(str(item) for item in payload.get("unexpected") or [])
    realistic = payload.get("photorealistic", True) is not False
    return Verdict(
        realistic and not missing and not misplaced and not unexpected, missing, unexpected, text, misplaced
    )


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
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                payload = json.load(response)
            break
        except urllib.error.HTTPError as error:  # re-raised as a picklable error so Modal can report it
            if error.code == 429 and attempt < RATE_LIMIT_RETRIES:
                time.sleep(float(error.headers.get("Retry-After") or 0) or 5 * (attempt + 1))
                continue
            raise RuntimeError(f"OpenRouter {error.code} for {model}: {error.read()[:300]!r}") from None
    return parse_verdict(payload["choices"][0]["message"]["content"] or "")
