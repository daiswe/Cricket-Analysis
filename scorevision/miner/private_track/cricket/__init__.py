"""Cricket delivery pipeline (SAM3 + vLLM + postprocess)."""

from scorevision.miner.private_track.cricket.main import predict_cricket_delivery_from_video

__all__ = ["predict_cricket_delivery_from_video"]
