import time
from fastapi import HTTPException
from scorevision.miner.private_track.predictor import predict_actions, predict_cricket_delivery
from scorevision.miner.private_track.video import delete_video, download_video
from scorevision.utils.schemas import ChallengeRequest, ChallengeResponse, PredictionPayload
from scorevision.miner.private_track.log_config import logger

# TODO: choose a single mode per miner deployment: "soccer_action" or "cricket_delivery".
MINER_MODE = "cricket_delivery"


async def handle_challenge(request: ChallengeRequest) -> ChallengeResponse:
    logger.info(f"Challenge received: {request.challenge_id}")
    start_time = time.perf_counter()
    video_path = None

    try:
        video_path = await download_video(request.video_url)

        if MINER_MODE == "cricket_delivery":
            prediction = await predict_cricket_delivery(video_path)
            processing_time = time.perf_counter() - start_time
            logger.info(
                "Cricket challenge completed: %s, time: %.1fs",
                request.challenge_id,
                processing_time,
            )
            return ChallengeResponse(
                challenge_id=request.challenge_id,
                prediction=PredictionPayload(type="cricket_delivery", item=prediction),
                processing_time=processing_time,
            )

        predictions = predict_actions(video_path)
        processing_time = time.perf_counter() - start_time

        logger.info(f"Challenge completed: {request.challenge_id}, predictions: {len(predictions)}, time: {processing_time:.1f}s")

        return ChallengeResponse(
            challenge_id=request.challenge_id,
            prediction=PredictionPayload(type="soccer_action", items=predictions),
            processing_time=processing_time,
        )

    except Exception as e:
        logger.error(f"Challenge failed: {request.challenge_id}, error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if video_path:
            delete_video(video_path)
