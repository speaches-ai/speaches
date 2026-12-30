from pathlib import Path

import anyio
from faster_whisper.utils import get_assets_path
from httpx import AsyncClient
import numpy as np
import pytest

from speaches.executors.silero_vad_v5 import MODEL_ID, SileroVADModel, SpeechTimestamp

FILE_PATH = "audio.wav"
ENDPOINT = "/v1/audio/speech/timestamps"


@pytest.mark.asyncio
async def test_speech_timestamps_basic(aclient: AsyncClient) -> None:
    extension = Path(FILE_PATH).suffix[1:]
    async with await anyio.open_file(FILE_PATH, "rb") as f:
        data = await f.read()
    res = await aclient.post(
        ENDPOINT, files={"file": (f"audio.{extension}", data, f"audio/{extension}")}, data={"model": MODEL_ID}
    )
    res.raise_for_status()
    data = res.json()
    speech_timestamps = [SpeechTimestamp.model_validate(x) for x in data]
    assert len(speech_timestamps) == 1


def test_silero_vad_limits_both_sessions_threads() -> None:
    assets = Path(get_assets_path())
    model = SileroVADModel(
        assets / "silero_encoder_v5.onnx",
        assets / "silero_decoder_v5.onnx",
        [("CPUExecutionProvider", {})],
    )
    for session in (model.encoder_session, model.decoder_session):
        options = session.get_session_options()
        assert options.inter_op_num_threads == 1
        assert options.intra_op_num_threads == 1

    audio = np.random.default_rng(0).normal(0, 0.001, (1, 512 * 16)).astype(np.float32)
    probabilities = model(audio)
    assert probabilities.shape == (1, 16, 1)
    assert np.isfinite(probabilities).all()


# TODO: add more tests
