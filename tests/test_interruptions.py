"""Interruptions with simulated playback, an isolated stop and an actual VAD fixture."""

import asyncio
import time

import numpy as np
import pytest

from localive.microphone import Utterance
from tests.test_live import FIXTURES, Client, CountingTurn, load_16k, speaking


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("Stop.", 1),
        ("Oui.", 2),
        ("Stop, quelle heure est-il ?", 2),
        ("Et demain ?", 2),
    ],
)
async def test_cut_silently_only_for_a_standalone_stop(heard, expected):
    c = Client(
        ["Voici une première réponse.", "La réponse suivante."], tts_seconds=0.45, heard=heard
    )
    try:
        await c.session.start({})
        await c.session.on_user_text("Raconte une histoire.")
        await speaking(c)
        await c.session.on_user_audio(
            Utterance(
                0,
                14400,
                np.zeros(14400, np.float32),
                time.monotonic(),
                480,
                False,
                echo_reference="Voici une première réponse.",
            )
        )
        await c.wait_turn()
        assert len(c.of("voice.interrupted")) == 1
        assert len(c.chat.calls) == expected
        assert len(c.tts.texts) == expected
        assert c.session.microphone == "open"
        assert c.of("session.input_transcript.delta")[-1]["overlap_checked"] is True
    finally:
        await c.session.close("test_end")


@pytest.mark.parametrize(
    ("heard", "reference", "expected"),
    [
        ("Voici une première réponse.", "Voici une première réponse.", False),
        ("Je préfère le thé.", "", True),
    ],
)
async def test_no_checked_flag_for_echo_or_missing_reference(heard, reference, expected):
    c = Client(["Voici une première réponse.", "La suite."], tts_seconds=0.3, heard=heard)
    try:
        await c.session.start({})
        await c.session.on_user_text("Bonjour.")
        await speaking(c)
        await c.session.on_user_audio(
            Utterance(
                0,
                16000,
                np.zeros(16000, np.float32),
                time.monotonic(),
                480,
                False,
                echo_reference=reference,
            )
        )
        await c.wait_turn()
        entries = c.of("session.input_transcript.delta")
        assert bool(entries) is expected
        assert not any(e.get("overlap_checked") for e in entries)
    finally:
        await c.session.close("test_end")


async def test_interrupt_pause_on_same_recording():
    async def measured(limit):
        turn = CountingTurn(0.1)
        c = Client(["Une longue réponse."], tts_seconds=8, turn=turn)
        try:
            if limit:
                c.session.config.turn.over_silence_ms = limit
            await c.session.start({})
            await c.session.on_user_text("Bonjour.")
            await speaking(c)
            samples = load_16k(FIXTURES / "wake_clock.wav")
            samples = np.concatenate((samples, np.zeros(16000, np.float32)))
            for i in range(0, len(samples), 512):
                await c.session.on_audio(samples[i : i + 512])
                await asyncio.sleep(0)
                if c.of("voice.user_turn"):
                    break
            assert len(c.of("voice.interrupted")) == 1
            assert not turn.calls
            return c.of("voice.user_turn")[0]["silence_ms"]
        finally:
            await c.session.close("test_end")

    previous, current = await measured(700), await measured(None)
    print(f"VAD silence, ms: {previous} -> {current}")
    assert previous >= 700 and 480 <= current < 550
    assert previous - current >= 160
