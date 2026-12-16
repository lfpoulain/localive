"""Local engine cache turnover and silent anticipation of hesitant requests."""

import asyncio

import numpy as np
import pytest

from localive.config import LlmConfig
from localive.live_tools import Turn
from localive.llm import ChatClient, Completion, LlmError, ToolCall
from localive.microphone import Utterance
from localive.replies import UNFINISHED_NOTE, heard_message
from localive.vad import CHUNK, Segmenter
from tests.test_live import SESSION, FakeTurn
from tests.test_live import client as client
from tests.test_llm import Http, Recording, Response, call, delta
from tests.test_vad import ScriptedVad


def exchange(i):
    return Turn([
        heard_message(np.full(1600, i / 100, dtype=np.float32)),
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": str(i), "type": "function",
             "function": {"name": "clock__read", "arguments": "{}"}}
        ]},
        {"role": "tool", "content": str(i), "tool_call_id": str(i)},
        {"role": "assistant", "content": f"Réponse {i}"},
    ])


@pytest.mark.parametrize("limit", [1, 3, 12])
async def test_sliding_cache_prepares_exact_next_prefix_without_expanding_history(client, limit):
    session = client().session
    session.config.llm.history_turns = limit
    http = Recording([delta("X", finish="length"), "[DONE]"])
    session.s.chat = ChatClient(http, session.config.llm)
    prefix = None
    for i in range(25):
        turn = exchange(i)
        session.history.append(turn)
        committed = session.replies._context()
        if prefix:
            assert committed[:-len(turn.messages)] == prefix
        assert len(session.history) == min(i + 1, limit)
        before = list(session.history)
        session.replies._prepare_next_window()
        if i + 1 < limit or limit == 1:
            assert not session.replies.pending
            continue
        await asyncio.gather(*session.replies.pending)
        assert before == session.history
        prefix = http.body["messages"][:-1]
        assert prefix == [committed[0], *committed[5:]]
        assert http.body["max_tokens"] == 1


async def test_speculation_respects_budget_without_evicting_committed_history(client):
    session = client().session
    session.config.llm.history_turns = 3
    session.config.brain.context = 2048
    large = Turn([{"role": "user", "content": "X" * 8000}])
    session.history = [exchange(1), large, exchange(3)]
    preview = session.replies._context(preview=exchange(4))
    assert preview[1:] == exchange(3).messages + exchange(4).messages
    session.replies.start_early(np.zeros(16000), unfinished=False)
    session.replies.cancel_early()
    assert session.history == [exchange(1), large, exchange(3)]


class BusyHttp(Http):
    def __init__(self):
        super().__init__([delta("Test.", finish="stop"), "[DONE]"])
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()
        self.count = 0

    def post(self, url, **kwargs):
        self.count += 1
        if self.count > 1:
            return super().post(url, **kwargs)

        class Blocked(Response):
            async def __aenter__(inner):
                self.started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    self.stopped.set()

        return Blocked([])


@pytest.mark.parametrize("action", ["next_session", "close", "interrupt"])
async def test_idle_warmup_yields_to_session_control_and_other_requests(client, action):
    session = client().session
    session.config.llm.history_turns = 2
    session.history = [exchange(1), exchange(2)]
    http = BusyHttp()
    chat = session.s.chat = ChatClient(http, session.config.llm)
    session.replies._prepare_next_window()
    await asyncio.wait_for(http.started.wait(), 1)
    if action == "close":
        await session.close("test")
    elif action == "interrupt":
        await session.interrupt()
    else:
        assert [x async for x in chat.stream([], None, Completion())] == ["Test."]
    await asyncio.wait_for(http.stopped.wait(), 1)
    await asyncio.sleep(0)
    assert not session.replies.pending


async def test_prefill_stays_local_private_and_never_queues_behind_a_question(monkeypatch):
    http = BusyHttp()
    chat = ChatClient(http, LlmConfig())

    async def ask():
        return [x async for x in chat.stream([], None, Completion())]

    foreground = asyncio.create_task(ask())
    await asyncio.wait_for(http.started.wait(), 1)
    await chat.prefill([], None)
    assert http.count == 1 and not foreground.done()
    foreground.cancel()
    with pytest.raises(asyncio.CancelledError):
        await foreground
    monkeypatch.setattr("localive.llm._dump", lambda _: pytest.fail("private prompt"))
    await chat.prefill([], None)
    assert http.count == 2
    chat.endpoint = "https://example.invalid"
    await chat.prefill([], None)
    assert http.count == 2


async def test_full_window_starts_background_work_without_dispatching_tools(client):
    c = client(tts_seconds=.05)
    session = c.session
    session.config.llm.history_turns = 2
    await session.start(SESSION)
    await asyncio.sleep(0)
    session.history = [exchange(1)]
    http = Recording([delta("Réponse.", finish="stop"), "[DONE]"])
    session.s.chat = ChatClient(http, session.config.llm)
    foreground = http.post

    def post(url, **kwargs):
        if kwargs["json"]["max_tokens"] == 1:
            http.events = [delta(calls=[call("{}")], finish="tool_calls"), "[DONE]"]
        return foreground(url, **kwargs)

    http.post = post
    await session.on_user_text("Bonjour.")
    await c.wait_turn()
    assert http.body["max_tokens"] == 1
    assert not any(e["event"].get("item") for e in c.of("response.event"))
    assert len(c.tts.texts) == 1


async def test_failed_anticipation_cannot_spoil_the_committed_response(client):
    c = client(["D'accord."], tts_seconds=.05)
    normal = c.chat.stream

    async def broken(*args, **kwargs):
        yield "Fragment abandonné."
        raise LlmError("incomplete")

    await c.session.start(SESSION)
    await asyncio.sleep(0)
    c.chat.stream = broken
    audio = np.zeros(16000, np.float32)
    c.session.replies.start_early(audio, unfinished=True)
    with pytest.raises(LlmError):
        await c.session.replies.early.task
    c.chat.stream = normal
    await c.session.on_user_audio(Utterance(0, len(audio), audio, 0, 3000, True))
    await c.wait_turn()
    assert [text for text, _ in c.tts.texts] == ["D'accord."]


@pytest.mark.parametrize("resume", ["none", "new_check", "one_packet"])
async def test_hesitation_preserves_silence_and_speculative_tools_wait_for_commit(client, resume):
    c = client(turn=FakeTurn(.1), tts_seconds=.05)
    s = c.session
    s.config.turn.max_silence_ms = 1792
    first = [1] * 6 + [0] * 7
    pause = [0] * 33
    later = [0] * 16 if resume == "none" else [1] * 4 + [0] * 56
    s.s.make_segmenter = lambda: Segmenter(ScriptedVad(first + pause + later))
    attempts = []

    async def stream(messages, tools, result, **kwargs):
        if kwargs.get("max_tokens") == 1:
            return
        if messages[-1]["role"] == "user" and UNFINISHED_NOTE in str(messages[-1]):
            attempts.append(True)
            result.tool_calls = [ToolCall("test", "clock__read", "{}")]
        else:
            result.text = "Voilà."
            yield result.text

    c.chat.stream = stream
    await s.start({**SESSION, "localive": {"metrics": True}})
    await s.on_audio(np.zeros(len(first) * CHUNK, np.float32))
    await s.mic.turn_task
    assert s.replies.early is None
    await s.on_audio(np.zeros(len(pause) * CHUNK, np.float32))
    await s.replies.early.task
    assert attempts == [True] and not c.of("response.event") and not c.tts.texts
    assert not c.of("session.input_transcript.delta") and not s.history
    if resume == "new_check":
        s.s.turn = FakeTurn(.95)
        later = later[:12]
    await s.on_audio(np.zeros(len(later) * CHUNK, np.float32))
    await c.wait_turn()
    assert attempts == [True]
    assert len(c.of("session.input_transcript.delta")) == 1
    calls = [e for e in c.of("response.event") if e["event"].get("item")]
    assert bool(calls) == (resume == "none")
    metrics = c.of("localive.turn")[0]
    assert metrics["smart_turn_score"] == {"none": .1, "new_check": .95,
                                           "one_packet": None}[resume]
    assert metrics["smart_turn_ms"] == (None if resume == "one_packet" else 1.0)
    if resume == "none":
        assert metrics["silence_ms"] == 1792
