import subprocess
import sys
import importlib.util
from pathlib import Path
from scorevision.miner.private_track.video import get_frame_count
from scorevision.utils.schemas import CricketDeliveryPrediction, FramePrediction


def predict_actions(video_path: Path) -> list[FramePrediction]:
    as_dir = Path(__file__).resolve().parent / "AS"
    if str(as_dir) not in sys.path:  # Make AS local packages importable (util/, model/, dataset/)
        sys.path.insert(0, str(as_dir))

    inference_module_path = as_dir / "inference.py"
    module_spec = importlib.util.spec_from_file_location("as_inference", inference_module_path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Could not load inference module from {inference_module_path}")
    inference_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(inference_module)
    run_video_inference = inference_module.run_video_inference

    resized_path = video_path.parent / (video_path.stem + "_resized.mkv")

    if not resized_path.exists():
        subprocess.run(
            [
                "ffmpeg", "-i", str(video_path),
                "-vf", "scale=1280:736",
                "-r", "25",
                "-an",
                "-y", str(resized_path),
            ],
            check=True,
        )


    results = run_video_inference(
        video_path=resized_path,
        model_name="SoccerNetBall_challenge1",
        inference_threshold=0.1,
    )

    predictions = []
    for result in results:
        predictions.append(
            FramePrediction(
                frame=int(result["frame"]),
                action=str(result["label"]),
                confidence=float(result.get("confidence", 1.0)),
            )
        )

    return predictions


async def predict_cricket_delivery(video_path: Path) -> CricketDeliveryPrediction:
    from scorevision.miner.private_track.cricket.main import (
        predict_cricket_delivery_from_video,
    )

    prediction = predict_cricket_delivery_from_video(video_path)
    return CricketDeliveryPrediction(**prediction.model_dump())
