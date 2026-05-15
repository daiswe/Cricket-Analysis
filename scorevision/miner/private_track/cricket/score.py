#!/usr/bin/env python3
"""Cricket-delivery scoring (self-contained clone of turbovision's private-track scoring).

The core function ``score_cricket_prediction_with_breakdown`` is a direct copy of
``turbovision/scorevision/validator/central/private_track/scoring.py`` — same name,
same inputs (``CricketDeliveryPrediction | None``, ``CricketDeliveryPrediction``),
same return ``(float, dict[str, float])``, and the same field weights / tolerances /
exact-match set.

To keep it self-contained without depending on the ``scorevision`` package, the
``CricketDeliveryPrediction`` Pydantic model from
``turbovision/scorevision/utils/schemas.py`` is reproduced here (just the fields and
validation aliases used by the scorer).

The convenience wrapper ``score_prediction_against_gt_file`` is what ``main.py``
calls: it accepts the dict produced by
``postprocess_score_overlay.postprocess_score_overlay_results`` plus a path to a
ground-truth JSON file, converts both sides to ``CricketDeliveryPrediction``, and
returns ``(score, breakdown)``.
"""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class CricketDeliveryPrediction(BaseModel):
    """Cricket delivery payload (mirrors ``scorevision.utils.schemas.CricketDeliveryPrediction``)."""

    model_config = ConfigDict(populate_by_name=True)

    match: str | None = None
    matchid: int | None = None
    inningsid: int | None = Field(default=None, validation_alias=AliasChoices("inningsid", "innings"))
    overid: int | None = Field(default=None, validation_alias=AliasChoices("overid", "over"))
    ball_in_over: int | None = Field(
        default=None,
        validation_alias=AliasChoices("ball_in_over", "ball"),
    )
    ballid: int | None = None
    xlsx_overs: str | float | None = None
    scorecard_overs: str | float | None = Field(
        default=None,
        validation_alias=AliasChoices("scorecard_overs", "overs"),
    )
    kph: float | None = None
    release_y: float | None = Field(default=None, validation_alias=AliasChoices("release_y", "rel_y"))
    release_z: float | None = Field(default=None, validation_alias=AliasChoices("release_z", "rel_z"))
    bounce_x: float | None = None
    bounce_y: float | None = None
    impact_x: float | None = None
    impact_y: float | None = None
    impact_z: float | None = None
    interception_distance: float | None = Field(
        default=None,
        validation_alias=AliasChoices("interception_distance", "inter_d"),
    )
    stump_y: float | None = None
    stump_z: float | None = None
    swing_angle: float | None = Field(
        default=None,
        validation_alias=AliasChoices("swing_angle", "swing_deg"),
    )
    deviation: float | None = Field(
        default=None,
        validation_alias=AliasChoices("deviation", "deviation_deg"),
    )
    runs: int | None = None
    wickets: int | None = Field(default=None, validation_alias=AliasChoices("wickets", "wkts"))


_CRICKET_FIELD_WEIGHTS: dict[str, float] = {
    "match": 0.005,
    "matchid": 0.005,
    "inningsid": 0.02,
    "overid": 0.02,
    "ball_in_over": 0.02,
    "ballid": 0.01,
    "xlsx_overs": 0.01,
    "scorecard_overs": 0.01,
    "kph": 0.16,
    "bounce_x": 0.18,
    "stump_y": 0.14,
    "deviation": 0.1,
    "swing_angle": 0.08,
    "stump_z": 0.08,
    "release_y": 0.02,
    "release_z": 0.02,
    "bounce_y": 0.02,
    "impact_x": 0.02,
    "impact_y": 0.02,
    "impact_z": 0.02,
    "interception_distance": 0.02,
    "runs": 0.01,
    "wickets": 0.01,
}

_CRICKET_FIELD_TOLERANCES: dict[str, float] = {
    "kph": 3.0,
    "release_y": 0.15,
    "release_z": 0.15,
    "bounce_x": 0.25,
    "bounce_y": 0.15,
    "impact_x": 0.25,
    "impact_y": 0.15,
    "impact_z": 0.15,
    "interception_distance": 0.25,
    "stump_y": 0.12,
    "stump_z": 0.12,
    "swing_angle": 2.0,
    "deviation": 2.0,
}

_EXACT_MATCH_FIELDS = {
    "match",
    "matchid",
    "inningsid",
    "overid",
    "ball_in_over",
    "ballid",
    "xlsx_overs",
    "scorecard_overs",
    "runs",
    "wickets",
}


def _normalize_exact_value(value: object) -> str:
    normalized = " ".join(str(value).strip().lower().split())
    try:
        numeric = Decimal(normalized)
    except (InvalidOperation, ValueError):
        return normalized
    if not numeric.is_finite():
        return normalized
    numeric_text = format(numeric.normalize(), "f")
    if "." in numeric_text:
        numeric_text = numeric_text.rstrip("0").rstrip(".")
    return numeric_text or "0"


def _score_exact_match(predicted: object, actual: object) -> float:
    if predicted is None or actual is None:
        return 0.0
    return 1.0 if _normalize_exact_value(predicted) == _normalize_exact_value(actual) else 0.0


def _score_numeric_match(predicted: object, actual: object, tolerance: float) -> float:
    if predicted is None or actual is None:
        return 0.0
    try:
        distance = abs(float(predicted) - float(actual))
    except (TypeError, ValueError):
        return 0.0
    if tolerance <= 0:
        return 1.0 if distance == 0 else 0.0
    if distance >= tolerance or abs(distance - tolerance) <= 1e-12:
        return 0.0
    return max(0.0, 1.0 - (distance / tolerance))


def score_cricket_prediction_with_breakdown(
    prediction: CricketDeliveryPrediction | None,
    ground_truth: CricketDeliveryPrediction,
) -> tuple[float, dict[str, float]]:
    """Clone of ``turbovision``'s ``score_cricket_prediction_with_breakdown``."""
    weighted_score = 0.0
    breakdown: dict[str, float] = {}

    for field_name, weight in _CRICKET_FIELD_WEIGHTS.items():
        predicted_value = getattr(prediction, field_name) if prediction is not None else None
        actual_value = getattr(ground_truth, field_name)
        if field_name in _EXACT_MATCH_FIELDS:
            field_score = _score_exact_match(predicted_value, actual_value)
        else:
            field_score = _score_numeric_match(
                predicted_value,
                actual_value,
                _CRICKET_FIELD_TOLERANCES[field_name],
            )
        breakdown[field_name] = field_score
        weighted_score += weight * field_score

    return max(0.0, min(1.0, weighted_score)), breakdown


def _unwrap_ground_truth_payload(gt_obj: dict[str, Any]) -> dict[str, Any]:
    """Pull the ``CricketDeliveryPrediction``-shaped sub-dict out of the on-disk envelope.

    The example GT files (``private-track/examples/videos/example*.json``) wrap the real
    payload under a top-level ``"prediction"`` key, next to ``"video_url"`` and
    ``"public_status"``. If that wrapper is present this returns ``gt_obj["prediction"]``;
    otherwise the dict is assumed to already be flat and is returned as-is.
    """
    inner = gt_obj.get("prediction")
    if isinstance(inner, dict):
        return inner
    return gt_obj


def score_prediction_against_gt_file(
    prediction: dict[str, Any] | None,
    ground_truth_path: str | Path,
) -> tuple[float, dict[str, float]]:
    """Score the post-processed prediction dict against a ground-truth JSON file.

    *prediction* is the dict returned by
    ``postprocess_score_overlay.postprocess_score_overlay_results`` (may be ``None``).
    *ground_truth_path* points to a JSON file. The expected on-disk shape is
    ``{"video_url": ..., "public_status": ..., "prediction": {...CricketDeliveryPrediction fields...}}``
    (matching ``private-track/examples/videos/example*.json``); a flat
    ``CricketDeliveryPrediction``-shaped object is also accepted.
    """
    gt_path = Path(ground_truth_path).expanduser().resolve()
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground-truth JSON not found: {gt_path}")
    gt_obj = json.loads(gt_path.read_text(encoding="utf-8"))
    if not isinstance(gt_obj, dict):
        raise ValueError(
            f"Ground-truth JSON must be a JSON object; got {type(gt_obj).__name__}"
        )

    gt_payload = _unwrap_ground_truth_payload(gt_obj)
    gt_model = CricketDeliveryPrediction(**gt_payload)
    pred_model = (
        CricketDeliveryPrediction(**prediction) if prediction is not None else None
    )
    return score_cricket_prediction_with_breakdown(pred_model, gt_model)
