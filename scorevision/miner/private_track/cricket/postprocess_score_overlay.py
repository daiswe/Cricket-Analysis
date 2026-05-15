#!/usr/bin/env python3
"""Post-process the outputs of ``main.run_pipeline`` into a ``CricketDeliveryPrediction``.

Single public entrypoint: ``postprocess_score_overlay_results(boxes, texts)``.

Inputs come straight from ``run_pipeline``:

- ``boxes``: ``list[list[(x1, y1, x2, y2)]]`` — deduped SAM3 xyxy per sampled frame.
- ``texts``: ``list[str]`` — raw vLLM ``chat/completions`` strings (one per frame).

For each frame the helper tries to parse the vLLM response as the score-bug JSON object
documented in ``prompt.txt`` (8 fields). After per-field aggregation it crafts a dict
shaped like ``turbovision/scorevision/utils/schemas.py::CricketDeliveryPrediction``.
Both input lists must have the same length.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

_SCORE_BUG_FIELDS: tuple[str, ...] = (
    "has_score_bug",
    "target",
    "overid",
    "ball_in_over",
    "kph",
    "kph_history",
    "runs",
    "wickets",
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(text, str) or not text.strip():
        return None, "empty response"

    s = text.strip()
    fence = _FENCE_RE.match(s)
    if fence:
        s = fence.group(1).strip()

    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None, "no JSON object found"

    candidate = s[start : end + 1]
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as e:
        return None, f"json decode error: {e.msg} at pos {e.pos}"

    if not isinstance(obj, dict):
        return None, "parsed value is not a JSON object"
    return obj, None


def _select_score_bug_fields(parsed: dict[str, Any]) -> dict[str, Any]:
    return {k: parsed.get(k) for k in _SCORE_BUG_FIELDS}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


_KPH_DEFAULT = 135.0
_KPH_MIN = 70.0
_KPH_MAX = 160.0
_RUNS_MAX_GAP = 6


def _aggregate_score_bug_stats(
    boxes: list[list[tuple[int, int, int, int]]],
    texts: list[str],
) -> dict[str, Counter]:
    """Walk frames and build per-field ``Counter`` distributions.

    Frames with unparseable JSON or ``has_score_bug=false`` are skipped. Null values per
    field are skipped. ``target`` keeps only positive numbers. ``overid`` and
    ``ball_in_over`` are merged into ``overid * 10 + ball_in_over``. ``kph_history`` is
    keyed as a ``tuple[float, ...]``. ``runs`` and ``wickets`` are swapped when both are
    present and ``wickets > runs`` (so the larger value is always counted as runs).
    """
    if len(boxes) != len(texts):
        raise ValueError(
            f"boxes/texts length mismatch: {len(boxes)} vs {len(texts)}"
        )

    target_stats: Counter[float] = Counter()
    over_ball_stats: Counter[int] = Counter()
    kph_stats: Counter[float] = Counter()
    kph_history_stats: Counter[tuple[float, ...]] = Counter()
    runs_stats: Counter[float] = Counter()
    wickets_stats: Counter[float] = Counter()

    for _bs, raw in zip(boxes, texts):
        parsed, _err = _extract_json_object(raw)
        if parsed is None:
            continue
        fields = _select_score_bug_fields(parsed)

        if not fields.get("has_score_bug"):
            continue

        runs = fields.get("runs")
        wickets = fields.get("wickets")
        if _is_number(runs) and _is_number(wickets) and wickets > runs:
            runs, wickets = wickets, runs

        if _is_number(runs):
            runs_stats[runs] += 1
        if _is_number(wickets):
            wickets_stats[wickets] += 1

        target = fields.get("target")
        if _is_number(target) and target > 0:
            target_stats[target] += 1

        overid = fields.get("overid")
        ball_in_over = fields.get("ball_in_over")
        if _is_number(overid) and _is_number(ball_in_over):
            over_ball_stats[int(overid) * 10 + int(ball_in_over)] += 1

        kph = fields.get("kph")
        if _is_number(kph):
            kph_stats[float(kph)] += 1

        kph_history = fields.get("kph_history")
        if isinstance(kph_history, list):
            cleaned = tuple(float(x) for x in kph_history if _is_number(x))
            if cleaned:
                kph_history_stats[cleaned] += 1

    return {
        "target": target_stats,
        "over_ball": over_ball_stats,
        "kph": kph_stats,
        "kph_history": kph_history_stats,
        "runs": runs_stats,
        "wickets": wickets_stats,
    }


def _innings_id_from_target(target_stats: Counter, n_frames: int) -> int:
    """``2`` when the top target is a positive integer seen in more than half the frames; else ``1``."""
    if not target_stats or n_frames <= 0:
        return 1
    top_value, top_count = target_stats.most_common(1)[0]
    if not _is_number(top_value):
        return 1
    if not float(top_value).is_integer() or top_value <= 0:
        return 1
    if top_count * 2 > n_frames:
        return 2
    return 1


def _decode_over_ball(over_ball_stats: Counter) -> tuple[int | None, int | None]:

    if not over_ball_stats:
        return None, None

    top2 = over_ball_stats.most_common(2)
    code = int(top2[0][0])

    if len(top2) >= 2:
        a = int(top2[0][0])
        b = int(top2[1][0])
        smaller, larger = (a, b) if a < b else (b, a)
        if a == smaller:
            code = smaller
        else:
            gap = larger - smaller
            is_reasonable = gap == 1 or (1 < gap < 6 and larger % 10 == 0)
            if is_reasonable:
                code = smaller
            else:
                code = larger - 1 if larger % 10 != 0 else larger - 10 + 5

    return code // 10 + 1, code % 10 + 1


def _select_kph(kph_stats: Counter) -> float:
    """Most common ``kph`` if it lies in ``[70, 160]``; otherwise the default ``135.0``."""
    if not kph_stats:
        return _KPH_DEFAULT
    top, _ = kph_stats.most_common(1)[0]
    val = float(top)
    if _KPH_MIN <= val <= _KPH_MAX:
        return val
    return _KPH_DEFAULT


def _runs_gap(runs_stats: Counter) -> int:
    """Difference between the top-2 most common ``runs``; 0 unless the gap is in ``[0, 6]``."""
    top2 = runs_stats.most_common(2)
    if len(top2) < 2:
        return 0
    a = float(top2[0][0])
    b = float(top2[1][0])
    gap = abs(a - b)
    if not gap.is_integer():
        return 0
    igap = int(gap)
    if 0 <= igap <= _RUNS_MAX_GAP:
        return igap
    return 0


def _wickets_gap(wickets_stats: Counter) -> int:
    """``1`` only when the top-2 most common ``wickets`` differ by exactly one; else ``0``."""
    top2 = wickets_stats.most_common(2)
    if len(top2) < 2:
        return 0
    a = float(top2[0][0])
    b = float(top2[1][0])
    return 1 if abs(a - b) == 1 else 0


def _craft_cricket_delivery_prediction(
    stats: dict[str, Counter],
    n_frames: int,
) -> dict[str, Any]:
    """Build a dict shaped like ``CricketDeliveryPrediction`` from aggregated counters."""
    overid, ball_in_over = _decode_over_ball(stats["over_ball"])
    return {
        "match": None,
        "matchid": None,
        "inningsid": _innings_id_from_target(stats["target"], n_frames),
        "overid": overid,
        "ball_in_over": ball_in_over,
        "ballid": (overid - 1) * 6 + ball_in_over,
        "xlsx_overs": f"{overid}.{ball_in_over:02d}",
        "scorecard_overs": f"{overid - 1}.{ball_in_over}",
        "kph": _select_kph(stats["kph"]),
        "release_y": -0.6,
        "release_z": 2.1,
        "bounce_x": None,
        "bounce_y": -0.25,
        "impact_x": None,
        "impact_y": None,
        "impact_z": None,
        "interception_distance": None,
        "stump_y": -0.25,
        "stump_z": None,
        "swing_angle": -0.3,
        "deviation": 0.3,
        "runs": _runs_gap(stats["runs"]),
        "wickets": _wickets_gap(stats["wickets"]),
    }


def postprocess_score_overlay_results(
    boxes: list[list[tuple[int, int, int, int]]],
    texts: list[str],
) -> dict[str, Any]:
    """Aggregate per-field stats and craft a ``CricketDeliveryPrediction``-shaped dict.

    Field rules:

    - ``inningsid``: ``2`` if the most common positive-integer target appears in **more
      than half** of the input frames; otherwise ``1``.
    - ``overid`` / ``ball_in_over``: decoded from the most common ``overid * 10 + ball_in_over``.
    - ``kph``: most common value if positive and in ``[70, 160]``; else defaults to ``135``.
    - ``runs``: difference between the top-2 most common cumulative ``runs`` values, but
      only if that gap is in ``[0, 6]``; defaults to ``0`` (also when only one value exists).
    - ``wickets``: ``1`` only when the top-2 most common cumulative ``wickets`` values
      differ by exactly one; else ``0``.
    """
    stats = _aggregate_score_bug_stats(boxes, texts)
    return _craft_cricket_delivery_prediction(stats, n_frames=len(texts))
