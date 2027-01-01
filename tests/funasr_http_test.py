from __future__ import annotations

from importlib.util import find_spec
import io
import sys
from typing import TYPE_CHECKING
import wave

from huggingface_hub import ModelCardData
import numpy as np
import pytest

from speaches.executors.funasr import FunasrModelManager
from speaches.executors.silero_vad_v5 import SileroVADModelManager

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from httpx import AsyncClient
    from pytest_mock import MockerFixture

MODEL_ID = "FunAudioLLM/SenseVoiceSmall"


@pytest.fixture
def funasr_model(mocker: MockerFixture) -> MagicMock:
    model = mocker.MagicMock()
    model.generate.return_value = [{"text": "<|en|><|NEUTRAL|><|Speech|><|woitn|>hello"}]
    mocker.patch.object(FunasrModelManager, "_load_fn", return_value=model)
    mocker.patch.object(SileroVADModelManager, "handle_vad_request", return_value=[])
    mocker.patch(
        "speaches.routers.stt.get_model_card_data_or_raise",
        return_value=ModelCardData(library_name="funasr", pipeline_tag="automatic-speech-recognition"),
    )
    return model


@pytest.fixture
def wav_upload() -> tuple[str, bytes, str]:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x10" * 1600)
    return "sample.wav", buffer.getvalue(), "audio/wav"


@pytest.fixture
def installed_funasr(mocker: MockerFixture) -> None:
    if find_spec("funasr") is None:
        # CI installs the default dependencies. Keep exercising the full HTTP path.
        postprocess = mocker.Mock()
        postprocess.rich_transcription_postprocess.return_value = "hello"
        mocker.patch("speaches.executors.funasr.find_spec", return_value=True)
        mocker.patch.dict(sys.modules, {"funasr.utils.postprocess_utils": postprocess})


@pytest.mark.asyncio
@pytest.mark.usefixtures("installed_funasr")
@pytest.mark.parametrize("response_format", ["json", "text"])
@pytest.mark.parametrize("language", [None, "zh"])
async def test_funasr_http_transcription(
    aclient: AsyncClient,
    funasr_model: MagicMock,
    wav_upload: tuple[str, bytes, str],
    response_format: str,
    language: str | None,
) -> None:
    data = {"model": MODEL_ID, "response_format": response_format}
    if language is not None:
        data["language"] = language
    response = await aclient.post("/v1/audio/transcriptions", data=data, files={"file": wav_upload})

    assert response.status_code == 200
    if response_format == "json":
        assert response.headers["content-type"] == "application/json"
        assert response.json()["text"] == "hello"
    else:
        assert response.headers["content-type"].startswith("text/plain")
        assert response.text == "hello"
    funasr_model.generate.assert_called_once()
    arguments = funasr_model.generate.call_args.kwargs
    np.testing.assert_allclose(arguments["input"], np.full(1600, 0.125, dtype=np.float32))
    assert arguments["language"] == (language or "auto")
    assert arguments["cache"] == {}
    assert arguments["use_itn"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_format", "stream", "rejected_option"),
    [
        ("verbose_json", "false", "verbose_json"),
        ("srt", "false", "srt"),
        ("vtt", "false", "vtt"),
        ("json", "true", "stream"),
        ("text", "true", "stream"),
    ],
)
async def test_funasr_http_rejects_unsupported_options_before_starting_response(
    aclient: AsyncClient,
    funasr_model: MagicMock,
    wav_upload: tuple[str, bytes, str],
    response_format: str,
    stream: str,
    rejected_option: str,
) -> None:
    response = await aclient.post(
        "/v1/audio/transcriptions",
        data={"model": MODEL_ID, "response_format": response_format, "stream": stream},
        files={"file": wav_upload},
    )

    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    assert rejected_option in response.json()["detail"]
    funasr_model.generate.assert_not_called()


@pytest.mark.asyncio
async def test_missing_funasr_extra(
    aclient: AsyncClient,
    funasr_model: MagicMock,
    wav_upload: tuple[str, bytes, str],
    mocker: MockerFixture,
) -> None:
    mocker.patch.dict(sys.modules, {"funasr": None})
    mocker.patch(
        "speaches.routers.misc.get_model_card_data_or_raise",
        return_value=ModelCardData(library_name="funasr", pipeline_tag="automatic-speech-recognition"),
    )
    response = await aclient.post("/v1/audio/transcriptions", data={"model": MODEL_ID}, files={"file": wav_upload})
    assert response.status_code == 503
    assert "uv sync --frozen --extra funasr" in response.json()["hint"]

    load = await aclient.post(f"/api/ps/{MODEL_ID}")
    assert load.status_code == 503
    assert MODEL_ID not in (await aclient.get("/api/ps")).json()["models"]
    funasr_model.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("installed_funasr")
@pytest.mark.parametrize("response_format", ["json", "text"])
@pytest.mark.parametrize("sample", [0, 1])
async def test_funasr_http_only_skips_digital_silence(
    aclient: AsyncClient,
    funasr_model: MagicMock,
    response_format: str,
    sample: int,
) -> None:
    # The VAD fixture returns no segments for both silence and quiet audio.
    response = await aclient.post(
        "/v1/audio/transcriptions",
        data={"model": MODEL_ID, "response_format": response_format},
        files={"file": ("quiet.pcm", sample.to_bytes(2, "little") * 1600, "audio/pcm")},
    )

    assert response.status_code == 200
    text = response.json()["text"] if response_format == "json" else response.text
    if sample:
        assert text == "hello"
        funasr_model.generate.assert_called_once()
    else:
        assert text == ""
        funasr_model.generate.assert_not_called()
        assert MODEL_ID not in (await aclient.get("/api/ps")).json()["models"]
