"""Tests for the Gemini Live TTS platform."""

import asyncio
import io
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock
import wave

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.gemini_live.const import (
    CONF_ENABLE_SOUND_RESPONSES,
    CONF_SUPPORT_BARGE_IN,
    DOMAIN,
    GEMINI_TURN_STORE_KEY,
)
from custom_components.gemini_live.runtime import AudioStream, TurnStore
from custom_components.gemini_live.tts import GeminiLiveTTS
from custom_components.gemini_live.utils import pcm_to_wav, streaming_wav_header


@dataclass
class _InterruptResponse:
    """Represent the response type provided by Core with interrupt support."""

    extension: str
    data_gen: AsyncGenerator[bytes]


@dataclass
class _LegacyResponse:
    """Represent the response type provided by older Core versions."""

    extension: str
    data_gen: AsyncGenerator[bytes]


class _TurnStore:
    def __init__(self, audio: AudioStream) -> None:
        self.audio = audio

    def take_streaming_audio(self, _message: str) -> AudioStream:
        return self.audio


async def _message_gen() -> AsyncGenerator[str]:
    yield "-- gemini live --"


@pytest.fixture(autouse=True)
def _core_supports_interruption(monkeypatch: pytest.MonkeyPatch):
    """Pretend Core provides the complete TTS interruption path."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.supports_tts_interruption",
        lambda: True,
    )


def _make_tts(*, barge_in: bool, audio: AudioStream) -> GeminiLiveTTS:
    entry = SimpleNamespace(
        entry_id="test-entry",
        data={},
        options={CONF_SUPPORT_BARGE_IN: barge_in},
    )
    entity = GeminiLiveTTS(entry)
    entity.hass = SimpleNamespace(
        data={DOMAIN: {entry.entry_id: {GEMINI_TURN_STORE_KEY: _TurnStore(audio)}}}
    )
    return entity


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
async def test_core_interrupt_support_is_only_used_for_barge_in(
    monkeypatch: pytest.MonkeyPatch,
    barge_in: bool,
) -> None:
    """Use Core's optional interruption API only when barge-in is enabled."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse",
        _InterruptResponse,
    )
    audio = AudioStream()
    on_audio_interrupt = Mock()
    entity = _make_tts(barge_in=barge_in, audio=audio)
    request = SimpleNamespace(
        message_gen=_message_gen(),
        on_audio_interrupt=on_audio_interrupt,
        options={},
    )

    response = await entity.async_stream_tts_audio(request)
    assert entity.supports_audio_interrupt is barge_in

    assert await anext(response.data_gen) == streaming_wav_header(
        16000 if barge_in else 24000
    )
    audio.interrupt()
    assert on_audio_interrupt.call_count == int(barge_in)
    audio.finish()
    await response.data_gen.aclose()


@pytest.mark.asyncio
async def test_barge_in_remains_compatible_with_legacy_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep streaming with barge-in disabled when Core has no interruption API."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse", _LegacyResponse
    )
    audio = AudioStream()
    entity = _make_tts(barge_in=False, audio=audio)
    request = SimpleNamespace(message_gen=_message_gen())

    response = await entity.async_stream_tts_audio(request)
    await anext(response.data_gen)
    audio.interrupt()
    audio.finish()
    await response.data_gen.aclose()


@pytest.mark.asyncio
async def test_interruptible_tts_rejects_non_native_audio() -> None:
    """Do not label native 16 kHz audio as a satellite's different requested rate."""
    entity = _make_tts(barge_in=True, audio=AudioStream())
    request = SimpleNamespace(options={"preferred_sample_rate": 48000})
    with pytest.raises(HomeAssistantError, match="16 kHz"):
        await entity.async_stream_tts_audio(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
@pytest.mark.parametrize("cached_audio", [False, True])
async def test_buffered_and_silent_wav_support_interruptible_playback(
    monkeypatch: pytest.MonkeyPatch, barge_in: bool, cached_audio: bool
) -> None:
    """Preserve PCM while framing every barge-in fallback as a streaming WAV."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse", _InterruptResponse
    )
    entity = _make_tts(barge_in=barge_in, audio=AudioStream())
    store = TurnStore()
    pcm = b"\x01\x02" * 100
    if cached_audio:
        store.add_audio("-- gemini live --", pcm_to_wav(pcm))
    else:
        pcm = b"\x00" * 32000
    entity.hass.data[DOMAIN][entity.entry.entry_id][GEMINI_TURN_STORE_KEY] = store
    request = SimpleNamespace(message_gen=_message_gen(), options={})

    response = await entity.async_stream_tts_audio(request)
    chunks = [chunk async for chunk in response.data_gen]
    if barge_in:
        assert chunks == [streaming_wav_header(), pcm]
    else:
        assert chunks == [pcm_to_wav(pcm)]
    with wave.open(io.BytesIO(b"".join(chunks)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        assert wav.readframes(wav.getnframes()) == pcm


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
async def test_placeholder_tts_waits_for_all_live_audio(barge_in: bool) -> None:
    """Issue #15: finishing placeholder text must not finish live playback."""
    cancelled = Mock()
    audio = AudioStream(on_cancel=cancelled)
    entity = _make_tts(barge_in=barge_in, audio=audio)
    text_finished = asyncio.Event()

    async def message() -> AsyncGenerator[str]:
        yield "-- gemini live -- unique-turn"
        text_finished.set()

    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=message(), options={})
    )
    assert await anext(response.data_gen) == streaming_wav_header(
        16000 if barge_in else 24000
    )
    await asyncio.wait_for(text_finished.wait(), 1)

    # Text is already exhausted, but more provider audio may still arrive.
    pending_chunk = asyncio.create_task(anext(response.data_gen))
    try:
        done, _ = await asyncio.wait([pending_chunk], timeout=0.05)
        assert not done
        await audio.add_chunk(b"first audio")
        assert await asyncio.wait_for(pending_chunk, 1) == b"first audio"
        await audio.add_chunk(b"last audio")
        audio.finish()
        assert await anext(response.data_gen) == b"last audio"
        with pytest.raises(StopAsyncIteration):
            await anext(response.data_gen)
        cancelled.assert_not_called()
    finally:
        pending_chunk.cancel()
        await asyncio.gather(pending_chunk, return_exceptions=True)
        await response.data_gen.aclose()


@pytest.mark.asyncio
async def test_closing_tts_cancels_live_audio_and_message_drain() -> None:
    """Closing playback must not wait for the remaining conversation text."""
    cancelled = Mock()
    audio = AudioStream(on_cancel=cancelled)
    await audio.add_chunk(b"audio")
    entity = _make_tts(barge_in=True, audio=audio)

    async def message() -> AsyncGenerator[str]:
        yield "-- gemini live --"
        await asyncio.Event().wait()

    request = SimpleNamespace(
        message_gen=message(), options={}, on_audio_interrupt=Mock()
    )
    response = await entity.async_stream_tts_audio(request)
    await anext(response.data_gen)
    assert await anext(response.data_gen) == b"audio"
    async with asyncio.timeout(1):
        await response.data_gen.aclose()
    cancelled.assert_called_once()
    audio.interrupt()
    request.on_audio_interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_sound_responses_keep_native_24k_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabling sound responses must not force 16 kHz downsampling when barge-in is off."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse",
        _InterruptResponse,
    )
    audio = AudioStream()
    entry = SimpleNamespace(
        entry_id="test-entry",
        data={},
        options={
            CONF_SUPPORT_BARGE_IN: False,
            CONF_ENABLE_SOUND_RESPONSES: True,
        },
    )
    entity = GeminiLiveTTS(entry)
    entity.hass = SimpleNamespace(
        data={DOMAIN: {entry.entry_id: {GEMINI_TURN_STORE_KEY: _TurnStore(audio)}}}
    )
    request = SimpleNamespace(
        message_gen=_message_gen(),
        on_audio_interrupt=Mock(),
        options={},
    )

    response = await entity.async_stream_tts_audio(request)
    assert await anext(response.data_gen) == streaming_wav_header(24000)
    audio.finish()
    await response.data_gen.aclose()


class _EmptyTurnStore:
    def take_streaming_audio(self, _message: str) -> None:
        return None

    def take_audio(self, _message: str) -> None:
        return None


class _FakeSession:
    def __init__(self, events: list[SimpleNamespace]) -> None:
        self._events = events
        self.sent_texts: list[str] = []

    async def __aenter__(self) -> "_FakeSession":
        return self

    async def __aexit__(self, *_args) -> None:
        return None

    async def send_text(self, text: str) -> None:
        self.sent_texts.append(text)

    async def receive(self) -> AsyncGenerator[SimpleNamespace]:
        for event in self._events:
            yield event


class _FakeClient:
    def __init__(self, sessions: list[_FakeSession]) -> None:
        self._sessions = list(sessions)
        self.calls = 0

    def connect(self, _config) -> _FakeSession:
        session = self._sessions[self.calls]
        self.calls += 1
        return session


@pytest.mark.asyncio
async def test_standalone_tts_streams_24k_wav(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When turn_store has no audio, GeminiLiveTTS streams live 24 kHz WAV once."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse",
        _InterruptResponse,
    )
    good_session = _FakeSession(
        [
            SimpleNamespace(audio=b"chunk1", turn_complete=False),
            SimpleNamespace(audio=b"chunk2", turn_complete=True),
        ]
    )
    fake_client = _FakeClient([good_session])

    async def _create_client(_hass, _api_key, affective_dialog: bool = False):
        assert affective_dialog is False
        return fake_client

    monkeypatch.setattr(
        "custom_components.gemini_live.tts.async_create_gemini_client",
        _create_client,
    )

    entry = SimpleNamespace(
        entry_id="test-entry",
        data={},
        options={CONF_SUPPORT_BARGE_IN: False},
    )
    entity = GeminiLiveTTS(entry)
    entity.hass = SimpleNamespace(
        data={
            DOMAIN: {
                entry.entry_id: {
                    GEMINI_TURN_STORE_KEY: _EmptyTurnStore(),
                    "api_key": "secret-key",
                    "model": "gemini-live-1",
                    "voice": "de-de-assistant-1",
                }
            }
        }
    )

    async def _say_hello() -> AsyncGenerator[str]:
        yield "Guten Morgen"

    request = SimpleNamespace(message_gen=_say_hello(), options={})
    response = await entity.async_stream_tts_audio(request)
    chunks = [chunk async for chunk in response.data_gen]

    assert fake_client.calls == 1
    assert good_session.sent_texts == ["Guten Morgen"]
    assert chunks == [streaming_wav_header(24000), b"chunk1", b"chunk2"]


@pytest.mark.asyncio
async def test_standalone_tts_skips_synthesis_for_sentinel_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Internal '-- gemini live --' sentinel messages must not trigger live synthesis."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse",
        _InterruptResponse,
    )
    create_called = False

    async def _create_client(*_args, **_kwargs):
        nonlocal create_called
        create_called = True
        raise AssertionError("Should not call Gemini API for sentinel message")

    monkeypatch.setattr(
        "custom_components.gemini_live.tts.async_create_gemini_client",
        _create_client,
    )

    entry = SimpleNamespace(
        entry_id="test-entry",
        data={},
        options={CONF_SUPPORT_BARGE_IN: False},
    )
    entity = GeminiLiveTTS(entry)
    entity.hass = SimpleNamespace(
        data={
            DOMAIN: {
                entry.entry_id: {
                    GEMINI_TURN_STORE_KEY: _EmptyTurnStore(),
                    "api_key": "secret-key",
                }
            }
        }
    )

    async def _sentinel() -> AsyncGenerator[str]:
        yield "-- gemini live -- abc123"

    request = SimpleNamespace(message_gen=_sentinel(), options={})
    response = await entity.async_stream_tts_audio(request)
    chunks = [chunk async for chunk in response.data_gen]

    assert create_called is False
    assert len(chunks) == 1
    assert chunks[0].startswith(b"RIFF")
