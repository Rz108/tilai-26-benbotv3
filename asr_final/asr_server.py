import base64

from asr_manager import ASRManager
from fastapi import FastAPI, Request

app = FastAPI()
manager = ASRManager()


@app.post("/asr")
async def asr(request: Request) -> dict[str, list[str]]:
    """Performs ASR on a batch of audio files.

    The request carries a list of base64 audio clips; we decode them all and run
    one batched transcription (windowed cross-clip CT2 batching) instead of a serial
    loop. Predictions are returned in the same order as the input instances.
    """
    inputs_json = await request.json()

    audio_bytes_list = [
        base64.b64decode(instance["b64"]) for instance in inputs_json["instances"]
    ]
    predictions = manager.asr_batch(audio_bytes_list)

    return {"predictions": predictions}


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint for the server."""
    return {"message": "health ok"}
