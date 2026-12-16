"""Voice, client tool exchange and playback with simulated devices only."""

import asyncio
import json
import time

import numpy as np
import pytest

from localive.home_control import CONTROL, confirmation, intent, switches
from localive.llm import ToolCall
from localive.microphone import Utterance
from tests.test_live import CLOCK_TOOL, Client

TOOL = {**CLOCK_TOOL, "name": CONTROL}
LAMP = "light.salon"
OTHERS = ["switch.lampe", "light.liseuse"]


def command(action="turn_off", extra=None):
    return ToolCall(
        "x",
        CONTROL,
        json.dumps(
            {
                "action": action,
                "entityId": LAMP,
                "additionalEntityIds": extra,
            }
        ),
    )


def result(confirmed=True):
    return {
        "schemaVersion": 1,
        "status": "succeeded",
        "error": None,
        "result": {
            "accepted": True,
            "confirmed": confirmed,
            "entity": {"id": LAMP, "state": "off" if confirmed else "on"},
        },
    }


def calls(c):
    return [
        ev["event"]["item"]
        for ev in c.of("response.event")
        if ev["event"]["type"] == "response.output_item.done"
    ]


async def audio(c):
    await c.session.on_user_audio(
        Utterance(0, 16000, np.zeros(16000, np.float32), time.monotonic(), 224, False)
    )


@pytest.mark.parametrize(
    ("heard", "action"),
    [
        ("Tu peux éteindre la lumière du salon ?", "turn_on"),
        ("Allume le salon.", "turn_off"),
        ("N’allume pas le salon.", "turn_on"),
        ("Est-ce que la lampe est éteinte ?", "turn_off"),
    ],
)
async def test_parakeet_vetoes_before_dispatch(heard, action):
    c = Client([[command(action)]], heard=heard, tts_seconds=0.02)
    try:
        await c.session.start({"tools": [TOOL]})
        await audio(c)
        await c.wait_turn()
        assert not calls(c) and len(c.tts.texts) == 1
        assert len(c.chat.calls) == 1
        assert c.chat.calls[0][0][-1]["content"][0]["type"] == "input_audio"
        assert not c.of("error")
    finally:
        await c.session.close("test_end")


@pytest.mark.parametrize("confirmed", [True, False])
async def test_no_premature_confirmation_and_no_second_answer(confirmed):
    c = Client(heard="Éteins la lampe", tts_seconds=0.02)
    c.tool_answers[CONTROL] = result(confirmed)

    async def stream(messages, tools, completion, max_tokens=None):
        if max_tokens == 1:
            return
        c.chat.calls.append((messages, tools))
        completion.text = "C’est fait. La lampe est éteinte. "
        yield completion.text
        assert not c.tts.texts
        completion.tool_calls = [command()]

    c.chat.stream = stream
    try:
        await c.session.start({"tools": [TOOL]})
        await audio(c)
        await c.wait_turn()
        assert len(calls(c)) == len(c.chat.calls) == len(c.tts.texts) == 1
        assert "éteint" in c.tts.texts[0][0] if confirmed else "pas pu" in c.tts.texts[0][0]
        assert "C’est fait" not in str(c.session.history[-1].messages)
    finally:
        await c.session.close("test_end")


@pytest.mark.parametrize("complete", [True, False])
async def test_partial_group_is_never_dispatched(complete):
    c = Client(
        [[command()], [command(extra=OTHERS if complete else None)]],
        tts_seconds=0.02,
        heard="Éteins les trois lumières.",
    )
    devices = [
        dict(entityId=i, status="succeeded", accepted=True, confirmed=i != OTHERS[-1])
        for i in [LAMP, *OTHERS]
    ]
    c.tool_answers[CONTROL] = {"status": "unknown", "result": {"devices": devices}}
    try:
        await c.session.start({"tools": [TOOL]})
        await audio(c)
        await c.wait_turn()
        assert len(calls(c)) == (1 if complete else 0)
        assert len(c.tts.texts) == 1
        if complete:
            assert json.loads(calls(c)[0]["arguments"])["additionalEntityIds"] == OTHERS
            assert "incertain" in c.tts.texts[0][0]
    finally:
        await c.session.close("test_end")


def test_no_claim_for_wrong_state_or_other_entity():
    for field, value in [("id", "light.autre"), ("state", "on")]:
        out = result()
        out["result"]["entity"][field] = value
        assert "pas pu" in confirmation(switches([command()]), {"x": json.dumps(out)})
    assert intent("Il y a trois lumières.").count == 3


async def test_duplicate_answers_removed_in_one_turn_but_explicit_repeat_works():
    answer = "Le vingt-cinq juin deux mille neuf."
    c = Client([answer + " " + answer, answer], tts_seconds=0.02)
    try:
        await c.session.start({"tools": [CLOCK_TOOL]})
        await c.session.on_user_text("Répète la date de ce spectacle.")
        await c.wait_turn()
        assert not calls(c)
        assert len(c.tts.texts) == 1
        assert c.session.history[-1].messages[-1]["content"] == answer
        await c.session.on_user_text("Répète.")
        await c.wait_turn(count=2)
        assert len(c.tts.texts) == 2
    finally:
        await c.session.close("test_end")


async def test_late_transcript_cannot_validate_another_turn():
    c = Client([[command()], [command()]], tts_seconds=0.02)
    c.tool_answers[CONTROL] = result()
    gate = asyncio.Event()
    real = c.session.s.transcriber.transcribe

    async def delayed(samples):
        await gate.wait()
        return await real(samples)

    c.session.s.transcriber.transcribe = delayed
    try:
        await c.session.start({"tools": [TOOL]})
        await audio(c)
        await c.wait_turn()
        assert not calls(c)
        c.session.s.transcriber.text = "Allume la lumière."
        gate.set()
        await audio(c)
        await c.wait_turn(count=2)
        assert not calls(c)
    finally:
        await c.session.close("test_end")


@pytest.mark.parametrize("accepted", [False, True])
async def test_same_fact_before_and_after_a_card_is_spoken_once(accepted):
    card = {**CLOCK_TOOL, "name": "ui__show_luna_card"}
    c = Client(tts_seconds=0.02)
    c.tool_answers[card["name"]] = {"accepted": accepted}
    answer = "La température est de vingt degrés."

    async def stream(messages, tools, completion, max_tokens=None):
        if max_tokens == 1:
            return
        c.chat.calls.append((messages, tools))
        completion.text = answer + " "
        yield completion.text
        if len(c.chat.calls) == 1:
            completion.tool_calls = [ToolCall("", card["name"], "{}")]

    c.chat.stream = stream
    try:
        await c.session.start({"tools": [card]})
        await c.session.on_user_text("Affiche la température.")
        await c.wait_turn()
        assert len(c.chat.calls) == (1 if accepted else 2) and len(calls(c)) == 1
        assert len(c.tts.texts) == 1
        assert str(c.session.history[-1].messages).count(answer) == 1
    finally:
        await c.session.close("test_end")


async def test_different_numbers_still_spoken_and_no_asr_required():
    c = Client(["Il fait 12 degrés. Il fait 13 degrés."], tts_seconds=0.02)
    try:
        await c.session.start({"tools": [TOOL], "localive": {"transcription": False}})
        await audio(c)
        await c.wait_turn()
        assert len(c.tts.texts) == 2
        assert not c.of("session.input_transcript.delta")
    finally:
        await c.session.close("test_end")
