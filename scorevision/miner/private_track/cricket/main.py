#!/usr/bin/env python3
"""Video → 1 Hz frames → SAM3 boxes per frame → vLLM batch (OpenAI API on :8010)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if not __package__:
    import postprocess_score_overlay as post
    import sam3_score_overlay_boxes as sam3
    import score as scoring
    from score import CricketDeliveryPrediction
    import vllm_score_overlay_batch as vl
else:
    from . import postprocess_score_overlay as post
    from . import sam3_score_overlay_boxes as sam3
    from . import score as scoring
    from .score import CricketDeliveryPrediction
    from . import vllm_score_overlay_batch as vl


def _read_frames_one_per_second(video_path: Path) -> list[tuple[int, np.ndarray]]:
    """Return ``(frame_index, bgr)`` for t = 0s, 1s, 2s, … while inside the video."""
    video_path = video_path.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Not a file: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or n_frames <= 0:
        cap.release()
        return []

    out: list[tuple[int, np.ndarray]] = []
    sec = 0.5
    try:
        while True:
            idx = int(round(sec * fps))
            if idx >= n_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            out.append((idx, bgr))
            sec += 1
    finally:
        cap.release()

    return out


def run_pipeline(video_path: Path) -> tuple[list[list[tuple[int, int, int, int]]], list[str]]:
    """SAM3 boxes (deduped xyxy per frame) then vLLM strings (same frame order)."""
    indexed = _read_frames_one_per_second(video_path)
    if not indexed:
        return [], []

    boxes_per_frame: list[list[tuple[int, int, int, int]]] = []
    try:
        for _idx, bgr in indexed:
            boxes_per_frame.append(sam3.detect_score_overlay_boxes_bgr(bgr))
    finally:
        sam3.unload_sam3()

    pil_frames: list[Image.Image] = []
    for _idx, bgr in indexed:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb))

    texts = vl.recognize_score_overlay_pil_batch(pil_frames)
    return boxes_per_frame, texts


def predict_cricket_delivery_from_video(video_path: Path) -> CricketDeliveryPrediction:
    """Run SAM3 + vLLM + postprocess and return a validated delivery prediction."""
    video_path = video_path.expanduser().resolve()
    logger = logging.getLogger(__name__)
    boxes, texts = run_pipeline(video_path)
    logger.info("frames=%d boxes_per_frame=%s", len(boxes), [len(b) for b in boxes])
    logger.info("vl_responses=%d", len(texts))
    prediction_dict = post.postprocess_score_overlay_results(boxes, texts)
    logger.info("CricketDeliveryPrediction: %s", prediction_dict)
    return CricketDeliveryPrediction(**prediction_dict)


def parse_cli() -> argparse.Namespace:
    argv = list(sys.argv[1:])
    if len(argv) >= 2 and argv[0] == "video_path":
        argv = argv[1:]

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "-v",
        "--video-path",
        type=Path,
        default=None,
        metavar="PATH",
    )
    args = p.parse_args(argv)
    if args.video_path is None:
        p.error("pass the video path as an argument or use --video PATH")
    args.video_path = args.video_path.expanduser().resolve()
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_cli()
    prediction = predict_cricket_delivery_from_video(args.video_path)
    print("--- CricketDeliveryPrediction ---")
    for key, value in prediction.model_dump().items():
        print(f"  {key}: {value!r}")

    gt_path = args.video_path.with_suffix(".json")
    if gt_path.is_file():
        score, breakdown = scoring.score_prediction_against_gt_file(
            prediction.model_dump(), gt_path
        )
        print(f"--- score (gt={gt_path.name}) ---")
        print(f"  total: {score:.4f}")
        for field_name, field_score in breakdown.items():
            print(f"  {field_name}: {field_score:.4f}")


if __name__ == "__main__":
    main()
