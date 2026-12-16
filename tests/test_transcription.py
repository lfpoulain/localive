"""Memory is a separate consumer of committed speech, never a turn detector."""

import asyncio
import time
from unittest.mock import AsyncMock

import numpy as np
import pytest

from localive.asr import Transcript
from localive.config import Config
from localive.microphone import Utterance
from tests.test_live import client  # noqa: F401
from tests.test_vad import FIXTURES, load_16k


def voice():
    return np.concatenate([load_16k(FIXTURES / "wake_clock.wav"), np.zeros(16000, np.float32)])


def option(value):
    return {"localive": {"transcription": value}}


async def test_no_pre_consent_audio_in_vad_preroll(client):  # noqa: F811
    c = client()
    s = c.session
    await s.start(option(False))
    await s.on_audio(np.zeros(801, np.float32))
    await update(s, True)
    sample = np.arange(1000, dtype=np.float32)
    s.transcription.submit(Utterance(0, 1000, sample, time.monotonic(), 0, False))
    queued = s.transcription.queue.get_nowait()
    assert queued.start == 801
    np.testing.assert_array_equal(queued.audio, sample[801:])


async def update(session, value):
    await session.handle({"type": "session.update", "session": option(value)})


@pytest.mark.parametrize("manual", [False, True])
async def test_cornelius_can_enable_after_identification(client, manual):  # noqa: F811
    assert Config().asr.enabled is False
    c = client(tts_seconds=0.05)
    session = c.session
    session.metrics = True
    session.config.asr.enabled = manual
    engine = session.s.transcriber
    engine.start = AsyncMock()
    await session.start(option(False) if manual else {})
    await session.on_audio(voice())
    await c.wait_turn()
    engine.start.assert_not_awaited()
    assert not c.of("session.input_transcript.delta")
    assert session.transcription.state == "off"
    await update(session, True)
    await update(session, True)
    await session.handle({"type": "session.update", "session": {"instructions": "Bonjour"}})
    await session.on_audio(voice())
    await c.wait_turn(count=2)
    engine.start.assert_awaited_once()
    assert session.transcription.state == "active"
    [event] = c.of("session.input_transcript.delta")
    assert event["memory_only"] is True and event["start_ms"] > 0
    await update(session, False)
    await session.on_audio(voice())
    await c.wait_turn(count=3)
    assert len(c.of("voice.user_turn")) == 3
    assert len(c.of("session.input_transcript.delta")) == 1
    assert [turn["asr_ms"] for turn in c.of("localive.turn")] == [None, 10, None]
    assert [turn["turn_id"] for turn in c.of("voice.user_turn")] == [1, 2, 3]
    assert all(turn["silence_ms"] >= 0 for turn in c.of("voice.user_turn"))
    assert [turn["turn_id"] for turn in c.of("localive.turn")] == [1, 2, 3]
    assert event["turn_id"] == 2
    assert 2 in {item["turn_id"] for item in c.of("session.output_transcript.delta")}
    assert session.config.asr.enabled == manual


async def test_revocation_discards_inflight_result_and_previously_queued_audio(client):  # noqa: F811
    c = client(tts_seconds=0.05)
    s = c.session
    started = asyncio.Event()

    async def delayed(audio):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return Transcript("Ancien profil", 1)

    s.s.transcriber.transcribe = delayed
    await s.start(option(True))
    await s.on_audio(voice())
    await asyncio.wait_for(started.wait(), 2)
    await c.wait_turn()
    await s.on_audio(voice())
    await c.wait_turn(count=2)
    assert s.transcription.queue.qsize() == 1
    await update(s, False)
    assert s.transcription.queue.empty()
    s.s.transcriber.transcribe = AsyncMock(return_value=Transcript("Nouveau profil", 0.1))
    await update(s, True)
    await s.on_audio(voice())
    await c.wait_turn(count=3)
    assert [e["delta"] for e in c.of("session.input_transcript.delta")] == ["Nouveau profil"]
    await s.close("test")
    assert not s.transcription.tasks


async def test_saturated_or_loading_asr_cannot_block_a_voice_turn(client):  # noqa: F811
    c = client(tts_seconds=0.05)
    s = c.session
    s.s.transcriber.start = asyncio.Event().wait
    await s.start(option(True))
    for i in range(10):
        s.transcription.submit(Utterance(i, i + 1, np.zeros(1), time.monotonic(), 0, False))
    assert s.transcription.queue.full()
    await s.on_audio(voice())
    await c.wait_turn()
    assert s.transcription.state == "loading"
    assert c.tts.texts and not c.of("session.input_transcript.delta")
    await s.close("test")
    assert not s.transcription.tasks


async def test_no_asr_engine_and_two_audio_requests_keep_context(client):  # noqa: F811
    c = client(tts_seconds=0.05)
    s = c.session
    s.s.transcriber = None
    await s.start(option(True))
    for count in (1, 2):
        await s.on_audio(voice())
        await c.wait_turn(count=count)
    assert s.transcription.state == "unavailable"
    assert len(c.of("voice.provider_warning")) == 1
    messages = [m for m in c.chat.calls[-1][0] if m["role"] == "user"]
    assert len(messages) == 2
    assert all(m["content"][0]["type"] == "input_audio" for m in messages)
