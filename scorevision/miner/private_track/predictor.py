import subprocess
from pathlib import Path
from pydantic import BaseModel, Field
from ball_action_spotting.scripts.ball_action.customized_predict import predict_video_from_path

class FramePrediction(BaseModel):
    frame: int = Field(ge=0)
    action: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)



def predict_actions(video_path: Path) -> list[FramePrediction]:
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

    results = predict_video_from_path(
        video_path=resized_path,
        experiment="ball_finetune_long_004",
        fold=0,
        gpu_id=0,
    )

    predictions = []
    for frame_id, action in results:
        if action.lower() == "pass":    
            predictions.append(FramePrediction(frame=frame_id, action=action))

    return predictions

if __name__ == "__main__":
    predictions = predict_actions(Path("/root/workspace/smart/b4fd089bdd614687a43458bd340fc8_timeline.mp4"))
    print(predictions)