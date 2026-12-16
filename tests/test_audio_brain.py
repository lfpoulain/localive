"""A brain that hears the user's voice itself (Fish Audio Realtime1-Mini-Thinker)."""

import asyncio
import base64
import io
import logging
import sys
import wave

import numpy as np
import pytest

from localive import settings
from localive.audio import wav_base64
from localive.catalog import BY_ID, REALTIME1
from localive.config import AUDIO_LLAMA_TAG, AUDIO_RUNTIME, Config
from localive.engines import Brain, EngineError
from localive.live_tools import Turn
from localive.llm import ToolCall
from localive.replies import add_note, heard_message, turn_tokens
from tests.test_live import SESSION, client  # noqa: F401 - the fixture
from tests.test_vad import FIXTURES, load_16k

SERVER = "llama-server.exe" if sys.platform == "win32" else "llama-server"
FOLDER = "models/Realtime1-Mini-Thinker"
MODEL = REALTIME1.path
ENCODER = f"{FOLDER}/mmproj-Realtime1-Mini-Thinker-Q8_0.gguf"


def touch(config, *paths):
    for path in paths:
        file = config.path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()


@pytest.fixture
def config(tmp_path):
    config = Config(root=tmp_path)
    touch(config, MODEL, ENCODER, f"{AUDIO_RUNTIME}/{SERVER}")
    return config


class Props:
    def __init__(self, body):
        self.body = body
        self.status = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def json(self, content_type=None):
        return self.body


class Http:
    def __init__(self, body):
        self.body = body

    def get(self, url, timeout=None):
        assert url.endswith("/props")
        return Props(self.body)


@pytest.mark.parametrize("modalities", [{"audio": True}, {"audio": False}, None])
async def test_realtime_requires_an_audio_capable_server(config, modalities):
    brain = Brain(config)
    if modalities and modalities["audio"]:
        await brain._probe_audio(Http({"modalities": modalities}))
        assert brain.hears_audio
    else:
        with pytest.raises(EngineError, match="n’accepte pas l’audio"):
            await brain._probe_audio(Http({"modalities": modalities}))
        assert not brain.hears_audio


def test_working_files_are_not_offered_as_models(config):
    touch(config, f"{FOLDER}/mtp-Realtime1-Mini-Thinker-Q8_0.gguf", f"{FOLDER}/imatrix-fr.gguf")
    choices, _ = settings.choices_for(settings.BY_KEY["brain.model"], config)
    assert choices == [REALTIME1.path]


def test_the_voice_is_sent_as_a_wav_file():
    samples = np.sin(np.linspace(0, 100, 16000)).astype(np.float32) * 0.5
    message = heard_message(samples)
    part = message["content"][0]
    assert part["type"] == "input_audio" and part["input_audio"]["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (16000, 1, 16000)
    assert wav_base64(samples) == part["input_audio"]["data"]


def test_audio_history_budgets_blocks_instead_of_base64_text():
    def cost(samples):
        return turn_tokens(Turn([heard_message(np.zeros(samples, dtype=np.float32))]))

    assert cost(16001) == cost(16000) + 13
    assert cost(32000) == cost(16001)


def test_a_note_joins_a_voice_message():
    messages = [heard_message(np.zeros(1600, dtype=np.float32))]
    add_note(messages, "Il est 14 h.", label="Contexte")
    assert messages[0]["content"][-1] == {"type": "text", "text": "[Contexte : Il est 14 h.]"}


def test_the_catalogue_downloads_the_encoder_and_the_runtime():
    assert BY_ID["realtime1-fr"] is REALTIME1
    assert REALTIME1.repo == "lfpoulain/Realtime1-Mini-Thinker-FR-GGUF"
    assert REALTIME1.paths == (f"{FOLDER}/Realtime1-Mini-Thinker-FR-E192-IQ2_S.gguf", ENCODER)
    family = [m for m in BY_ID.values() if m.family == "Fish Audio"]
    assert [m.id for m in family] == [
        "realtime1-fr", "realtime1-fr-light", "realtime1-fr-light-k6", "realtime1-mini-thinker"]
    k6 = BY_ID["realtime1-fr-light-k6"]
    assert k6.repo == REALTIME1.repo
    assert k6.paths == (f"{FOLDER}/Realtime1-Mini-Thinker-FR-Light-E128-K6-IQ2_S.gguf", ENCODER)
    for model in family:  # one folder: they share the audio encoder
        assert model.runtime == AUDIO_LLAMA_TAG and model.folder == FOLDER
        assert model.paths[1] == ENCODER


async def speak(c, fixture="wake_clock.wav"):
    await c.session.handle({"type": "session.start", "session": SESSION})
    speech = load_16k(FIXTURES / fixture)
    silence = np.zeros(16000, dtype=np.float32)
    pcm = (np.concatenate([silence, speech, silence]) * 32767).astype("<i2").tobytes()
    for i in range(0, len(pcm), 2560):
        await c.session.handle({"type": "session.input_audio.append",
                                "audio": base64.b64encode(pcm[i:i + 2560]).decode()})
    await c.wait_turn()


async def test_voice_is_kept_for_tool_rounds_and_history(client):  # noqa: F811
    c = client([[ToolCall("x", "clock__read", "{}")], "Il est quatorze heures cinq."])
    await speak(c)
    first, _ = c.chat.calls[0]
    part = first[-1]["content"][0]
    assert first[-1]["role"] == "user" and part["type"] == "input_audio"
    assert len(base64.b64decode(part["input_audio"]["data"])) > 16000  # about a second or more
    # The second round (after the tool) still answers that voice; history keeps the voice.
    second, _ = c.chat.calls[1]
    assert second[-3]["content"][0]["type"] == "input_audio"
    assert c.session.history[-1].messages[0]["content"] == [part]
    # Cornelius still receives the transcript.
    assert c.of("session.input_transcript.delta")[0]["delta"] == "Cornelius, quelle heure est-il ?"


async def test_history_keeps_user_audio_even_without_asr(client):  # noqa: F811
    c = client(["Il est quatorze heures cinq."])
    c.session.config.asr.enabled = False
    await speak(c)
    assert not c.of("session.input_transcript.delta")
    await c.session.on_user_text("Et demain ?")
    await c.wait_turn(count=2)
    history = [m["content"] for m in c.chat.calls[-1][0] if m["role"] == "user"]
    assert history[0][0]["type"] == "input_audio"
    assert history[-1].startswith("Et demain ?")


async def test_a_typed_request_is_never_sent_as_audio(client):  # noqa: F811
    c = client(["D'accord."])
    await c.session.handle({"type": "session.start", "session": SESSION})
    await c.session.on_user_text("Allume le salon.")
    await c.wait_turn()
    first, _ = c.chat.calls[0]
    user = [m for m in first if m["role"] == "user"][-1]
    assert isinstance(user["content"], str)


async def test_blocked_asr_never_delays_tools_or_playback(client):  # noqa: F811
    c = client([[ToolCall("x", "clock__read", "{}")], "Il est midi."])
    accepted = asyncio.Event()
    c.session.config.turn.wait_for_reply = True
    started = asyncio.Event()
    transcribe = c.session.s.transcriber.transcribe

    async def delayed(audio):
        started.set()
        await accepted.wait()
        return await transcribe(audio)

    c.session.s.transcriber.transcribe = delayed
    await c.session.start(SESSION)
    speech = load_16k(FIXTURES / "wake_clock.wav")
    await c.session.on_audio(np.concatenate([speech, np.zeros(16000, np.float32)]))
    await asyncio.wait_for(started.wait(), 2)
    await c.wait_turn()
    assert c.tts.texts and not c.session.mic.held
    assert not c.of("session.input_transcript.delta")
    accepted.set()
    await asyncio.sleep(0)
    assert c.of("session.input_transcript.delta")[0]["memory_only"]
    calls = [e for e in c.of("response.event") if e["event"]["type"] == "response.output_item.done"]
    assert len(calls) == 1
    assert calls[0]["event"]["item"]["name"] == "clock__read"
    assert len(c.chat.calls) == 2  # one audio request plus the result of the tool


async def test_closing_during_early_generation_releases_the_engine(client):  # noqa: F811
    c = client()
    generating = asyncio.Event()
    stopped = asyncio.Event()

    async def blocked(messages, tools, result, **kwargs):
        if kwargs.get("max_tokens") == 1:
            return
        generating.set()
        try:
            await asyncio.Event().wait()
            yield "Jamais joué."
        finally:
            stopped.set()

    c.chat.stream = blocked
    await c.session.start(SESSION)
    c.session.replies.start_early(np.zeros(16000, dtype=np.float32), unfinished=False)
    await asyncio.wait_for(generating.wait(), 2)
    await c.session.close("client_closed")
    assert stopped.is_set() and not c.session.replies.pending
    assert not c.tts.texts


async def test_speculative_tool_call_cannot_escape_an_unfinished_turn(client):  # noqa: F811
    import threading

    release = threading.Event()

    def unfinished(audio):
        release.wait(3)
        return 0.1, 25

    c = client([[ToolCall("x", "clock__read", "{}")]], turn=unfinished)
    await c.session.start(SESSION)
    try:
        speech = load_16k(FIXTURES / "wake_clock.wav")
        await c.session.on_audio(np.concatenate([speech, np.zeros(4800, np.float32)]))
        await asyncio.sleep(0)
        await asyncio.wait_for(c.session.replies.early.task, 2)
        assert not c.of("response.event")
    finally:
        release.set()
    await c.session.mic.turn_task
    assert not c.of("response.event") and not c.of("session.input_transcript.delta")
    assert not c.tts.texts


@pytest.mark.parametrize("failure", ["empty", "load", "decode"])
async def test_transcription_is_optional_even_when_requested(client, failure):  # noqa: F811
    from unittest.mock import AsyncMock

    c = client(["Je réponds."], heard="")
    if failure != "empty":
        method = "start" if failure == "load" else "transcribe"
        setattr(c.session.s.transcriber, method, AsyncMock(side_effect=RuntimeError("privé")))
    await speak(c)
    assert len(c.chat.calls) == 1 and c.tts.texts
    assert not c.of("session.input_transcript.delta")
    assert bool(c.of("voice.provider_warning")) == (failure != "empty")
    assert "privé" not in str(c.events)


async def test_a_request_that_differs_cancels_the_early_one(client):  # noqa: F811
    c = client(["D'accord."])
    await c.session.handle({"type": "session.start", "session": SESSION})
    early_audio = np.zeros(16000, dtype=np.float32)
    c.session.replies.start_early(early_audio, unfinished=False)
    early = c.session.replies.early
    await c.session.on_user_text("Allume le salon.")  # typed: no voice, another request
    await c.wait_turn()
    assert early.task.cancelled() or early.task.done()
    assert c.session.replies.early is None
    user = [m for m in c.chat.calls[-1][0] if m["role"] == "user"][-1]
    assert user["content"] == "Allume le salon."


async def test_with_smart_turn_the_brain_starts_at_the_end_of_turn_check(client, caplog):  # noqa: F811
    from tests.test_live import FakeTurn

    caplog.set_level(logging.INFO, logger="localive.live")
    c = client(["Il est quatorze heures cinq."], turn=FakeTurn(0.95))
    await c.session.handle({"type": "session.start", "session": SESSION})
    speech = load_16k(FIXTURES / "wake_clock.wav")
    for i in range(0, len(speech), 1280):
        await c.session.on_audio(speech[i:i + 1280])
    silence = np.zeros(1280, dtype=np.float32)
    for _ in range(6):  # past the 200 ms check
        await c.session.on_audio(silence)
        await asyncio.sleep(0.01)
    await c.wait_turn()
    assert len(c.chat.calls) == 1  # started at the check, adopted by the reply
    sent = c.chat.calls[0][0][-1]["content"][0]["input_audio"]["data"]
    assert len(base64.b64decode(sent)) < (len(speech) + 16000) * 2  # no long trailing silence
    assert "réponse anticipée" in caplog.text


async def test_speech_that_goes_on_cancels_the_early_request(client):  # noqa: F811
    from tests.test_live import FakeTurn

    c = client(["D'accord."], turn=FakeTurn(0.1))  # Smart Turn: not finished
    await c.session.handle({"type": "session.start", "session": SESSION})
    speech = load_16k(FIXTURES / "wake_clock.wav")
    for i in range(0, len(speech), 1280):
        await c.session.on_audio(speech[i:i + 1280])
    silence = np.zeros(1280, dtype=np.float32)
    for _ in range(6):
        await c.session.on_audio(silence)
        await asyncio.sleep(0.01)
    for _ in range(50):
        await asyncio.sleep(0.02)
        if c.chat.calls:
            break
    await asyncio.sleep(0.1)
    assert c.session.replies.early is None  # the check said "not finished": request cancelled
    assert c.session._reply is None


def test_the_page_knows_which_models_hear(config):
    touch(config, "models/Qwen/q.gguf")
    page = settings.schema(config)
    brain = next(g for g in page["groups"] if g["id"] == "brain")
    model = next(s for s in brain["settings"] if s["key"] == "brain.model")
    assert model["choices"] == [REALTIME1.path]
    assert model["choice_labels"][REALTIME1.path] == REALTIME1.label
    kept = {s["key"] for s in brain["settings"]}
    assert {"brain.model", "llm.temperature", "llm.max_tokens"} <= kept
    assert not kept & {"brain.backend", "brain.reasoning_level", "routing.enabled",
                       "brain.external_model", "llm.lmstudio_reasoning"}


async def test_realtime_is_offered_the_full_catalogue(client):  # noqa: F811
    c = client(["D'accord."])
    many = [{"type": "function", "name": f"tool_{i}__run", "description": "x" * 600,
             "parameters": {"type": "object", "properties": {}}} for i in range(8)]
    session = {**SESSION, "delegation": {"type": "responses", "responses": {
        "instructions": "", "tools": many}}}
    await c.session.handle({"type": "session.start", "session": session})
    await c.session.on_user_text("Que sais-tu faire ?")
    await c.wait_turn()
    assert [t["function"]["name"] for t in c.chat.calls[0][1]] == [t["name"] for t in many]
