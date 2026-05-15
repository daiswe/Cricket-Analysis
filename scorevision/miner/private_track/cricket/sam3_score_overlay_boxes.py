#!/usr/bin/env python3
"""SAM3 score-overlay detection: core inference + BGR-only wrapper (hardcoded thresholds)."""

from __future__ import annotations

import gc
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from accelerate import Accelerator
from torch import no_grad
from transformers import Sam3Model, Sam3Processor

logger = logging.getLogger(__name__)

# Local clone of https://huggingface.co/MTerryJack/sam3 (gitignored; see ensure_sam3_weights).
_DEFAULT_SAM3_WEIGHTS_DIR = Path(__file__).resolve().parent / "sam3_weights"
_SAM3_WEIGHTS_DIR = Path(os.environ.get("SAM3_WEIGHTS_DIR", _DEFAULT_SAM3_WEIGHTS_DIR)).expanduser()

# Hardcoded SAM3 / overlay defaults (single entrypoint: ``detect_score_overlay_boxes_bgr``).
PROMPT = "score overlay"
IOU_THRESHOLD = 0.5
PROB_THRESHOLD = 0.5
MOSAIC = 0
MASK_BIN_THRESHOLD = 0.5

_sam_model: Sam3Model | None = None
_sam_processor: Sam3Processor | None = None
_sam_device: Any | None = None


@dataclass
class DetectedObject:
    class_name: str
    confidence: float
    area: int
    bbox: tuple[int, int, int, int]
    mask: np.ndarray


@dataclass
class _TileInfo:
    offset_x: int
    offset_y: int
    width: int
    height: int


def _generate_tiles(
    bgr: np.ndarray, divisions: int
) -> tuple[list[_TileInfo], list[np.ndarray]]:
    h, w = bgr.shape[:2]
    if divisions <= 1:
        return (
            [_TileInfo(offset_x=0, offset_y=0, width=w, height=h)],
            [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)],
        )

    N = divisions
    tile_w = w // N
    tile_h = h // N
    tiles_info: list[_TileInfo] = []
    tile_images: list[np.ndarray] = []

    for i in range(N):
        for j in range(N):
            ox = j * tile_w
            oy = i * tile_h
            cw = tile_w if j < N - 1 else w - ox
            ch = tile_h if i < N - 1 else h - oy
            tiles_info.append(_TileInfo(offset_x=ox, offset_y=oy, width=cw, height=ch))
            tile_images.append(cv2.cvtColor(bgr[oy : oy + ch, ox : ox + cw], cv2.COLOR_BGR2RGB))

    return tiles_info, tile_images


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _revise_mask(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return mask

    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    if n <= 1:
        return mask

    areas = [(i, int((labels == i).sum())) for i in range(1, n)]
    if not areas:
        return mask
    mx = max(a for _, a in areas)
    big = [(lid, a) for lid, a in areas if a >= mx / 50]
    big.sort(key=lambda t: -t[1])
    keep = {lid for lid, _ in big[:3]}
    revised = np.zeros_like(mask, dtype=bool)
    for lid in keep:
        revised |= labels == lid

    return revised


def _suppress_overlapping_detections_score_overlay(
    instances: list[DetectedObject],
    iou_threshold: float = 0.5,
) -> list[DetectedObject] | None:
    if len(instances) < 2:
        return instances

    instances.sort(key=lambda x: x.area, reverse=True)

    min_ratio = 3
    for instance in instances:
        width = instance.bbox[2] - instance.bbox[0]
        height = instance.bbox[3] - instance.bbox[1]
        ratio = width / height
        if ratio > min_ratio:
            return [instance]
    return []


def ensure_sam3_weights() -> Path:
    """Verify the on-disk SAM3 checkpoint directory exists (clone once; see cricket/README or AGENTS.md)."""
    weights_dir = _SAM3_WEIGHTS_DIR.resolve()
    if not (weights_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"SAM3 weights not found at {weights_dir}. Clone locally, e.g.\n"
            f"  cd {weights_dir.parent}\n"
            "  git clone --depth 1 https://huggingface.co/MTerryJack/sam3 sam3_weights"
        )
    return weights_dir


def load_model() -> tuple[Sam3Model, Sam3Processor, Any]:
    accelerator = Accelerator()
    device = accelerator.device
    logger.info("Using device: %s", device)

    weights_dir = ensure_sam3_weights()
    logger.info("Loading SAM3 from local path: %s", weights_dir)
    processor = Sam3Processor.from_pretrained(str(weights_dir))
    model = Sam3Model.from_pretrained(str(weights_dir)).to(device)
    model.eval()
    logger.info("Model loaded.")

    return model, processor, device


def run_inference(
    model: Sam3Model,
    processor: Sam3Processor,
    device: Any,
    bgr: np.ndarray,
    prompts: list[str],
    output_prob_thresh: float | Sequence[float] = PROB_THRESHOLD,
    mask_bin_thresh: float = MASK_BIN_THRESHOLD,
    mosaic: int = MOSAIC,
) -> list[DetectedObject]:
    if isinstance(output_prob_thresh, (int, float)):
        prompt_thresholds = [float(output_prob_thresh)] * len(prompts)
    else:
        prompt_thresholds = [float(v) for v in output_prob_thresh]
        if len(prompt_thresholds) == 1 and len(prompts) > 1:
            prompt_thresholds = prompt_thresholds * len(prompts)
        elif len(prompt_thresholds) != len(prompts):
            raise ValueError(
                "output_prob_thresh must be a single value or match the number of prompts "
                f"(got {len(prompt_thresholds)} thresholds for {len(prompts)} prompts)."
            )

    num_divisions = mosaic + 1
    tiles_info, tile_images = _generate_tiles(bgr, num_divisions)

    img_inputs = processor(images=tile_images, return_tensors="pt").to(device)

    with no_grad():
        vision_embeds = model.get_vision_features(pixel_values=img_inputs.pixel_values)

    full_h, full_w = bgr.shape[:2]
    instances: list[DetectedObject] = []

    for prompt_text, prompt_thresh in zip(prompts, prompt_thresholds):
        text_inputs = processor(text=prompt_text, return_tensors="pt").to(device)
        text_inputs_repeated = {
            k: v.repeat(*([len(tiles_info)] + [1] * (v.ndim - 1)))
            for k, v in text_inputs.items()
        }

        with no_grad():
            outputs = model(vision_embeds=vision_embeds, **text_inputs_repeated)

        batched_results = processor.post_process_instance_segmentation(
            outputs,
            threshold=prompt_thresh,
            mask_threshold=mask_bin_thresh,
            target_sizes=img_inputs["original_sizes"].tolist(),
        )

        for tile_info, tile_result in zip(tiles_info, batched_results):
            for mask, score in zip(tile_result["masks"], tile_result["scores"]):
                local_mask = mask.cpu().numpy() > 0.5
                if not np.any(local_mask):
                    continue

                global_mask = np.zeros((full_h, full_w), dtype=bool)
                h, w = local_mask.shape
                y1, x1 = tile_info.offset_y, tile_info.offset_x
                y2 = min(y1 + h, full_h)
                x2 = min(x1 + w, full_w)
                global_mask[y1:y2, x1:x2] = local_mask[: y2 - y1, : x2 - x1]

                global_mask = _revise_mask(global_mask)

                area = int(global_mask.sum())
                if area == 0:
                    continue

                instances.append(
                    DetectedObject(
                        class_name=prompt_text,
                        confidence=float(score),
                        area=area,
                        bbox=_bbox_from_mask(global_mask),
                        mask=global_mask,
                    )
                )

    return instances


def run_score_overlay_detection(
    model: Sam3Model,
    processor: Sam3Processor,
    device: Any,
    bgr: np.ndarray,
    *,
    prompts: list[str],
    output_prob_thresh: float | Sequence[float] = PROB_THRESHOLD,
    mask_bin_thresh: float = MASK_BIN_THRESHOLD,
    mosaic: int = MOSAIC,
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[list[DetectedObject], list[DetectedObject]]:
    raw = run_inference(
        model,
        processor,
        device,
        bgr,
        prompts=prompts,
        output_prob_thresh=output_prob_thresh,
        mask_bin_thresh=mask_bin_thresh,
        mosaic=mosaic,
    )
    suppressed = _suppress_overlapping_detections_score_overlay(
        raw, iou_threshold=iou_threshold
    )
    deduped = suppressed if suppressed is not None else []
    return raw, deduped


def unload_sam3() -> None:
    """Drop cached SAM3 weights from GPU (call after finishing all frame detections)."""
    global _sam_model, _sam_processor, _sam_device
    if _sam_model is None and _sam_processor is None:
        return
    logger.info("Unloading SAM3 model/processor from device…")
    try:
        import torch

        if _sam_model is not None:
            del _sam_model
        if _sam_processor is not None:
            del _sam_processor
        _sam_model = _sam_processor = _sam_device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        _sam_model = _sam_processor = _sam_device = None
        gc.collect()


def preload_sam3() -> None:
    """Load SAM3 weights into process memory (call at server startup)."""
    _ensure_sam3_loaded()


def _require_sam3_loaded() -> tuple[Sam3Model, Sam3Processor, Any]:
    if _sam_model is None or _sam_processor is None or _sam_device is None:
        raise RuntimeError("SAM3 is not loaded; call preload_sam3() during server startup")
    return _sam_model, _sam_processor, _sam_device


def _ensure_sam3_loaded() -> tuple[Sam3Model, Sam3Processor, Any]:
    global _sam_model, _sam_processor, _sam_device
    if _sam_model is not None and _sam_processor is not None and _sam_device is not None:
        return _sam_model, _sam_processor, _sam_device
    logger.info("Loading SAM3 (first call)…")
    _sam_model, _sam_processor, _sam_device = load_model()
    return _sam_model, _sam_processor, _sam_device


def detect_score_overlay_boxes_bgr(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Run SAM3 score-overlay detection on one BGR frame; returns deduped xyxy boxes.

    All non-image parameters are fixed in this module (prompt, thresholds, mosaic).
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("bgr must be HxWx3 uint8/float BGR")
    model, processor, device = _ensure_sam3_loaded()
    _, deduped = run_score_overlay_detection(
        model,
        processor,
        device,
        bgr,
        prompts=[PROMPT],
        output_prob_thresh=PROB_THRESHOLD,
        mask_bin_thresh=MASK_BIN_THRESHOLD,
        mosaic=MOSAIC,
        iou_threshold=IOU_THRESHOLD,
    )
    return [tuple(int(x) for x in o.bbox) for o in deduped]
