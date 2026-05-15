#!/usr/bin/env python3
"""Batch score-overlay VL inference via OpenAI-compatible vLLM (localhost:8010).

Single public entrypoint: ``recognize_score_overlay_pil_batch(frames)`` — one user message
per frame (hardcoded prompt from ``private-track/prompt.txt`` at authoring time + image).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import textwrap
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

# --- Hardcoded service + generation defaults ---
_VLLM_BASE_URL = "http://127.0.0.1:8010/v1"
_VLLM_MAX_TOKENS = 128
_VLLM_TEMPERATURE = 1.5
_RECOGNITION_BATCH_SIZE = 8
_REQUEST_TIMEOUT_SEC = 600.0
# JPEG is far faster to encode than PNG at broadcast resolution; quality is enough for score-bug OCR.
_IMAGE_JPEG_QUALITY = 85

# Copied from private-track/prompt.txt (keep in sync if you edit the file).
_SCORE_OVERLAY_USER_PROMPT = textwrap.dedent("""
    ## Task

    You are analyzing a broadcast cricket match frame. Your task is to inspect the visible score bug and extract the current match situation accurately.

    Use only information visible in the image. Do not guess, infer, or fill missing values from cricket knowledge.

    ## JSON Output

    Return a JSON object with exactly these 8 fields:

    {
        "has_score_bug": true or false,
        "target": number or null,
        "overid": number or null,
        "ball_in_over": number or null,
        "kph": number or null,
        "kph_history": array of numbers or null,
        "runs": number or null,
        "wickets": number or null
    }

    Field meanings:

    - "has_score_bug": true if a score bug is visible, otherwise false.
    - "target": the score set by the opposing team in the first innings, which the batting team is chasing. Only extract this if the number is explicitly labeled "target" on screen.
    - "overid": completed over number. For 12.4 overs, return 12.
    - "ball_in_over": ball number within the over. For 12.4 overs, return 4.
    - "kph": bowling speed of the latest/current/last ball, numeric value only.
    - "kph_history": visible list of ball speeds in the current over, in order if possible.
    - "runs": batting team's current total runs. For 156/4, return 156.
    - "wickets": batting team's wickets lost. For 156/4, return 4.

    ## Rules

    - Return null for any value that is not visible, unreadable, or uncertain.
    - If a speed history/list is visible, set "kph_history" to those speeds and "kph" to the last one. If only a single speed is visible, set "kph" to that value and "kph_history" to null.
    - If no score bug is visible, set "has_score_bug" to false and all other fields to null.
    - Return the JSON object and nothing else. No explanations, no descriptions.
    - The JSON must contain exactly the 8 requested fields.
""")


def _pil_image_to_jpeg_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=_IMAGE_JPEG_QUALITY)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def _vllm_resolve_model_id(base_url: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError(f"vLLM GET {url} failed: {e}") from e
    data = payload.get("data") or []
    if not data or not isinstance(data[0], dict) or not data[0].get("id"):
        raise RuntimeError(f"vLLM /v1/models returned no models: {payload!r}")
    mid = str(data[0]["id"])
    logger.info("vLLM model id (from /v1/models): %s", mid)
    return mid


def _vllm_chat_completion_image(
    *,
    base_url: str,
    model: str,
    image_b64_jpeg: str,
    user_text: str,
    max_tokens: int,
    temperature: float,
    request_timeout_sec: float = _REQUEST_TIMEOUT_SEC,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64_jpeg}"},
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=request_timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"vLLM POST {url} HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"vLLM POST {url} failed: {e}") from e

    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"vLLM response missing choices: {payload!r}")
    msg = (choices[0].get("message") or {}) if isinstance(choices[0], dict) else {}
    content = msg.get("content")
    if not isinstance(content, str):
        raise RuntimeError(f"vLLM unexpected message content: {payload!r}")
    return content.strip()


def recognize_score_overlay_pil_batch(frames: list[Image.Image]) -> list[str]:
    """Run vLLM chat/completions for each PIL image; returns model text in the same order.

    *frames* is the only input: prompt text and HTTP settings are fixed in this module.
    """
    if not frames:
        return []

    base_url = _VLLM_BASE_URL
    model_id = _vllm_resolve_model_id(base_url, explicit=None)
    user_prompt = _SCORE_OVERLAY_USER_PROMPT.strip()

    logger.info("Recognizing score overlay with vLLM")
    jobs: list[tuple[int, str]] = []
    for i, pil in enumerate(frames):
        jobs.append((i, _pil_image_to_jpeg_base64(pil)))
    logger.info("Jobs created: %d", len(jobs))

    n = len(jobs)
    results: list[str | None] = [None] * n
    bs = max(1, _RECOGNITION_BATCH_SIZE)

    def _one(oi: int, b64: str) -> tuple[int, str]:
        text = _vllm_chat_completion_image(
            base_url=base_url,
            model=model_id,
            image_b64_jpeg=b64,
            user_text=user_prompt,
            max_tokens=_VLLM_MAX_TOKENS,
            temperature=_VLLM_TEMPERATURE,
        )
        return oi, text

    logger.info(
        "vLLM batch: %d frames, wave_size=%d, base_url=%s",
        n,
        bs,
        base_url,
    )

    for start in range(0, n, bs):
        chunk = jobs[start : start + bs]
        if len(chunk) == 1:
            oi, b64 = chunk[0]
            oi2, text = _one(oi, b64)
            results[oi2] = text
        else:
            with ThreadPoolExecutor(max_workers=min(bs, len(chunk))) as ex:
                futures = {ex.submit(_one, oi, b64): oi for oi, b64 in chunk}
                for fut in as_completed(futures):
                    oi2, text = fut.result()
                    results[oi2] = text

    out: list[str] = []
    for t in results:
        if t is None:
            raise RuntimeError("internal error: missing vLLM result slot")
        out.append(t)
    return out
