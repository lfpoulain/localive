"""Only a completed date calculation may replace a provisional spoken duration."""

import asyncio
import time

import numpy as np
import pytest

from localive.llm import ToolCall
from localive.microphone import Utterance
from localive.text import speakable_french
from tests.test_live import CLOCK_TOOL, Client

DATE = "date__difference"
CARD = "ui__show_luna_card"
TOOLS = [{**CLOCK_TOOL, "name": name} for name in (DATE, CARD)]


def mixed_reply(*rounds):
    """Like llama-server, finish the call after streaming the text, even within a word."""
    c = Client(tts_seconds=.02)
    c.tool_answers[DATE] = {"status": "succeeded", "result": {"days": 6383}}
    c.tool_answers[CARD] = {"accepted": True}

    async def stream(messages, tools, result, max_tokens=None):
        if max_tokens == 1:
            return
        text, tool = rounds[len(c.chat.calls)]
        c.chat.calls.append((list(messages), tools))
        for char in text:
            result.text += char
            yield char
        if tool:
            result.tool_calls = [ToolCall("", tool, "{}")]

    c.chat.stream = stream
    return c


@pytest.mark.parametrize(("estimate", "early"), [
    ("Cela fait 6 136 jours depuis cette date. Je confirme.", False),
    ("Cela fait **6136 jours**.", True),
    ("Cela fait dix-sept ans et six mois.", False),
    ("Cela fait 192 mois", False),
    # SentenceChunker cuts the long clause before the unit.
    ("Voici " + "la durée " * 11 + "6136 jours.", False),
])
async def test_estimate_before_calculation_never_reaches_voice_or_history(estimate, early):
    correct = "Cela fait 6 383 jours."
    c = mixed_reply((estimate, DATE), (correct, CARD), ("", None))
    try:
        await c.session.start({"tools": TOOLS, "localive": {"transcription": False}})
        if early:
            audio = np.zeros(16000, dtype=np.float32)
            c.session.replies.start_early(audio, unfinished=False)
            await asyncio.wait_for(c.session.replies.early.task, 2)
            assert not c.tts.texts
            await c.session.on_user_audio(Utterance(0, len(audio), audio,
                                                    time.monotonic(), 0, False))
        else:
            await c.session.on_user_text("Et en jours ?")
        await c.wait_turn()
        assert len(c.chat.calls) == 2  # an accepted card never needs a third round
        assert [text for text, _ in c.tts.texts] == [speakable_french(correct)]
        for messages in [c.chat.calls[1][0], c.session.history[-1].messages]:
            call = next(m for m in messages if m.get("tool_calls"))
            assert call["content"] == ""
            assert call["tool_calls"][0]["function"]["name"] == DATE
        assert correct in str(c.session.history[-1].messages)
        assert not c.of("error")
    finally:
        await c.session.close("test_end")


@pytest.mark.parametrize("tool", [None, CARD])
async def test_duration_without_date_call_is_spoken_and_kept_in_order(tool):
    c = mixed_reply(("Cela dure deux jours. Puis le salon ferme.", tool), ("", None))
    try:
        await c.session.start({"tools": TOOLS})
        await c.session.on_user_text("Combien de temps dure le salon ?")
        await c.wait_turn()
        assert [text for text, _ in c.tts.texts] == [
            "Cela dure deux jours.", "Puis le salon ferme."
        ]
        assert c.session.history[-1].messages[1]["content"] == (
            "Cela dure deux jours. Puis le salon ferme."
        )
    finally:
        await c.session.close("test_end")


@pytest.mark.parametrize(("tools", "sentence"), [
    (TOOLS, "Je vérifie cela."),
    ([CLOCK_TOOL], "Cela dure deux jours."),
])
async def test_normal_text_still_streams_before_the_model_finishes(tools, sentence):
    c = Client(tts_seconds=.02)
    before_end = []

    async def stream(messages, tools, result, max_tokens=None):
        if max_tokens == 1:
            return
        result.text = sentence + " "
        yield result.text
        before_end.append(bool(c.session._reply_sentences))

    c.chat.stream = stream
    try:
        await c.session.start({"tools": tools})
        await c.session.on_user_text("Dis-moi.")
        await c.wait_turn()
        assert before_end == [True]
        assert [text for text, _ in c.tts.texts] == [sentence]
    finally:
        await c.session.close("test_end")
