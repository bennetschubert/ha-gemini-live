"""Tests for native 24 kHz sound responses and post-audioStreamEnd silence timeout."""

import asyncio
from types import SimpleNamespace

import pytest
from homeassistant.components.stt import SpeechResultState
from homeassistant.const import CONF_LLM_HASS_API

import gemini_live.stt as stt_mod
from gemini_live.const import (
    CONF_ENABLE_SOUND_RESPONSES,
    CONF_RESPONSE_TIMEOUT,
)
from gemini_live.live import LiveEvent, LiveToolCall
from gemini_live.runtime import AudioStream
from gemini_live.sounds import load_sound_pcm
from gemini_live.stt import GeminiLiveSTT
from gemini_live.utils import resample_16k_to_24k

from test_stt_barge_in import (
    AUDIO_A,
    MIC_CHUNK,
    FakeHass,
    MicStream,
    ScriptedClient,
    ScriptedSession,
    _bind_client,
    _make_entity,
    _metadata,
)

CONVERSATION_ID = "conversation-silence"


class SilentTimeoutSession(ScriptedSession):
    """Receive loop stays idle forever after microphone audio ends."""

    def __init__(self) -> None:
        super().__init__(support_barge_in=False)
        self.ended = asyncio.Event()

    async def end_audio(self) -> None:
        await super().end_audio()
        self.ended.set()

    async def receive(self):
        await asyncio.Event().wait()
        yield  # pragma: no cover


class SlowReplyAfterTranscriptSession(ScriptedSession):
    """Emits input_transcript quickly, then delivers audio slower than no-speech timeout."""

    def __init__(self, delay: float) -> None:
        super().__init__(support_barge_in=False)
        self._delay = delay

    async def send_tool_responses(self, responses) -> None:
        pass

    async def receive(self):
        yield LiveEvent(input_transcript="wie spät ist es")
        await asyncio.sleep(self._delay)
        yield LiveEvent(audio=AUDIO_A)
        yield LiveEvent(turn_complete=True)


class Sound24kSession(ScriptedSession):
    """Calls play_sound with sound responses enabled."""

    def __init__(self) -> None:
        super().__init__(support_barge_in=False)
        self.tool_responses = []

    async def send_tool_responses(self, responses) -> None:
        self.tool_responses.extend(responses)

    async def receive(self):
        yield LiveEvent(input_transcript="licht an")
        yield LiveEvent(tool_calls=[LiveToolCall("play_sound", "1", {})])
        yield LiveEvent(turn_complete=True)


class Native24kSpeechSession(ScriptedSession):
    """Emits native 24 kHz model audio with sound responses enabled."""

    def __init__(self) -> None:
        super().__init__(support_barge_in=False)

    async def receive(self):
        yield LiveEvent(input_transcript="hallo")
        yield LiveEvent(audio=AUDIO_A)
        yield LiveEvent(turn_complete=True)


def _mic_with_chunk() -> MicStream:
    mic = MicStream()
    mic.put(MIC_CHUNK)
    mic.close()
    return mic


def _set_conv(monkeypatch: pytest.MonkeyPatch, conv_id: str = CONVERSATION_ID) -> None:
    monkeypatch.setattr(
        stt_mod,
        "active_pipeline_context",
        lambda *_args, **_kwargs: (conv_id, None, None),
    )


@pytest.mark.asyncio
async def test_post_audio_end_silence_closes_without_waiting_response_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Silent follow-up after audioStreamEnd must close after POST_AUDIO_END_NO_SPEECH_TIMEOUT."""
    monkeypatch.setattr(stt_mod, "POST_AUDIO_END_NO_SPEECH_TIMEOUT", 0.05)
    # Bypass HA 2026.12 FakeIssueRegistry defer_to_refresh mismatch in unit test harness.
    monkeypatch.setattr(stt_mod, "_clear_api_issues", lambda *_args: None)

    hass = FakeHass()
    entity, manager, turns = _make_entity(
        hass,
        {"api_key": "k", CONF_LLM_HASS_API: [], CONF_RESPONSE_TIMEOUT: 30},
        GeminiLiveSTT,
    )
    session = SilentTimeoutSession()
    _bind_client(entity, ScriptedClient(session))

    _set_conv(monkeypatch)
    mic = _mic_with_chunk()

    async with asyncio.timeout(1.0):
        result = await entity.async_process_audio_stream(_metadata(), mic.chunks())

    assert session.ended.is_set()
    assert result.result == SpeechResultState.SUCCESS
    assert result.text is not None
    turn = turns.take_voice_turn(CONVERSATION_ID, result.text)
    assert turn is not None
    assert turn.assistant_text == ""
    assert turn.complete_conversation is True


def _mic_with_chunk() -> MicStream:
    mic = MicStream()
    mic.put(MIC_CHUNK)
    mic.close()
    return mic


def _set_conv(monkeypatch: pytest.MonkeyPatch, conv_id: str = CONVERSATION_ID) -> None:
    monkeypatch.setattr(
        stt_mod,
        "active_pipeline_context",
        lambda *_args, **_kwargs: (conv_id, None, None),
    )


@pytest.mark.asyncio
async def test_transcript_activity_prevents_early_no_speech_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once provider activity arrives, full response_timeout applies instead of 4s silence cap."""
    monkeypatch.setattr(stt_mod, "POST_AUDIO_END_NO_SPEECH_TIMEOUT", 0.05)
    monkeypatch.setattr(stt_mod, "_clear_api_issues", lambda *_args: None)

    hass = FakeHass()
    entity, _manager, turns = _make_entity(
        hass,
        {
            "api_key": "k",
            CONF_LLM_HASS_API: [],
            CONF_RESPONSE_TIMEOUT: 5,
            CONF_ENABLE_SOUND_RESPONSES: True,
        },
        GeminiLiveSTT,
    )
    session = SlowReplyAfterTranscriptSession(delay=0.15)
    _bind_client(entity, ScriptedClient(session))

    _set_conv(monkeypatch)
    mic = _mic_with_chunk()

    result = await entity.async_process_audio_stream(_metadata(), mic.chunks())

    assert result.result == SpeechResultState.SUCCESS
    assert result.text == "wie spät ist es"
    turn = turns.take_voice_turn(CONVERSATION_ID, result.text)
    assert turn is not None
    stream = turn.audio
    assert isinstance(stream, AudioStream)
    chunks = [c async for c in stream.async_chunks()]
    assert b"".join(chunks) == AUDIO_A


def _mic_with_chunk() -> MicStream:
    mic = MicStream()
    mic.put(MIC_CHUNK)
    mic.close()
    return mic


def _set_conv(monkeypatch: pytest.MonkeyPatch, conv_id: str = CONVERSATION_ID) -> None:
    monkeypatch.setattr(
        stt_mod,
        "active_pipeline_context",
        lambda *_args, **_kwargs: (conv_id, None, None),
    )


@pytest.mark.asyncio
async def test_sound_responses_keep_24k_for_speech_and_upsample_cue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With sound responses enabled, speech stays native 24 kHz and cue is upsampled to 24 kHz."""
    monkeypatch.setattr(stt_mod, "_clear_api_issues", lambda *_args: None)

    hass = FakeHass()
    entity, _manager, turns = _make_entity(
        hass,
        {
            "api_key": "k",
            CONF_LLM_HASS_API: [],
            CONF_ENABLE_SOUND_RESPONSES: True,
        },
        GeminiLiveSTT,
    )

    # 1. Native speech passes through untouched at 24 kHz (not downsampled to 16 kHz).
    speech_session = Native24kSpeechSession()
    _bind_client(entity, ScriptedClient(speech_session))
    _set_conv(monkeypatch, "conv-speech")
    mic1 = _mic_with_chunk()
    res1 = await entity.async_process_audio_stream(_metadata(), mic1.chunks())
    turn1 = turns.take_voice_turn("conv-speech", res1.text)
    assert turn1 is not None
    stream1 = turn1.audio
    assert isinstance(stream1, AudioStream)
    assert b"".join([c async for c in stream1.async_chunks()]) == AUDIO_A

    # 2. Bundled 16 kHz done.wav cue is upsampled to 24 kHz to match the TTS 24 kHz header.
    sound_session = Sound24kSession()
    _bind_client(entity, ScriptedClient(sound_session))
    _set_conv(monkeypatch, "conv-sound")
    mic2 = _mic_with_chunk()
    res2 = await entity.async_process_audio_stream(_metadata(), mic2.chunks())
    turn2 = turns.take_voice_turn("conv-sound", res2.text)
    assert turn2 is not None
    stream2 = turn2.audio
    assert isinstance(stream2, AudioStream)
    played = b"".join([c async for c in stream2.async_chunks()])
    assert played == resample_16k_to_24k(load_sound_pcm())
