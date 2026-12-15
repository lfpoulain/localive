"""A brain that hears the user's voice itself (Fish Audio Realtime1-Mini-Thinker)."""

import asyncio
import base64
import io
import logging
import sys
import wave

import numpy as np
import pytest

from localive import install, settings
from localive.audio import wav_base64
from localive.catalog import BY_ID, REALTIME1
from localive.config import AUDIO_LLAMA_TAG, LLAMA_TAG, VULKAN_RUNTIME, Config
from localive.engines import Brain, audio_projector, audio_runtime
from localive.live import add_note, heard_message
from localive.llm import ToolCall
from tests.test_live import SESSION, client  # noqa: F401 - the fixture
from tests.test_vad import FIXTURES, load_16k

SERVER = "llama-server.exe" if sys.platform == "win32" else "llama-server"
FOLDER = "models/Realtime1-Mini-Thinker"
MODEL = f"{FOLDER}/Realtime1-Mini-Thinker-FR-IQ2.gguf"
ENCODER = f"{FOLDER}/mmproj-Realtime1-Mini-Thinker-Q8_0.gguf"


def touch(config, *paths):
    for path in paths:
        file = config.path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()


@pytest.fixture
def config(tmp_path):
    config = Config(root=tmp_path)
    config.brain.model = MODEL
    touch(config, MODEL, ENCODER, f"{VULKAN_RUNTIME}/{SERVER}")
    return config


def test_the_audio_encoder_next_to_the_model_is_found(config):
    assert audio_projector(config) == config.path(ENCODER)
    config.brain.audio_input = "off"
    assert audio_projector(config) is None
    config.brain.audio_input = "auto"
    config.brain.backend = "ollama"
    assert audio_projector(config) is None


def test_without_an_encoder_the_brain_reads_the_transcript(config):
    config.path(ENCODER).unlink()
    assert audio_projector(config) is None


def test_the_encoder_named_like_the_model_wins(config):
    touch(config, f"{FOLDER}/mmproj-Other-Model-F16.gguf")
    assert audio_projector(config) == config.path(ENCODER)


def test_the_audio_runtime_is_the_same_variant_at_the_newer_tag():
    assert audio_runtime(VULKAN_RUNTIME) == f".runtime/llama/{AUDIO_LLAMA_TAG}-vulkan"
    assert audio_runtime(f".runtime/llama/{LLAMA_TAG}-cuda12") == (
        f".runtime/llama/{AUDIO_LLAMA_TAG}-cuda12")
    assert audio_runtime("C:/llama/mine") == "C:/llama/mine"  # chosen by hand: kept


def test_the_brain_loads_the_encoder_with_the_newer_llama_cpp(config):
    touch(config, f"{audio_runtime(VULKAN_RUNTIME)}/{SERVER}")
    command = Brain(config).command()
    assert command[0] == str(config.path(audio_runtime(VULKAN_RUNTIME)) / SERVER)
    assert command[command.index("--mmproj") + 1] == str(config.path(ENCODER))


def test_without_the_newer_llama_cpp_the_brain_starts_without_the_encoder(config, caplog):
    brain = Brain(config)
    command = brain.command()
    assert command[0] == str(config.path(VULKAN_RUNTIME) / SERVER)
    assert "--mmproj" not in command and brain.projector is None
    assert AUDIO_LLAMA_TAG in caplog.text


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


@pytest.mark.parametrize(("modalities", "hears"), [
    ({"vision": False, "audio": True}, True), ({"audio": False}, False), (None, False)])
async def test_the_server_says_whether_the_model_hears(config, modalities, hears):
    brain = Brain(config)
    await brain._probe_audio(Http({"modalities": modalities} if modalities else {}))
    assert brain.hears_audio is hears


def test_working_files_are_not_offered_as_models(config):
    touch(config, f"{FOLDER}/mtp-Realtime1-Mini-Thinker-Q8_0.gguf", f"{FOLDER}/imatrix-fr.gguf")
    listed = settings.gguf_models(config)
    assert MODEL in listed
    assert not any(n in p for p in listed for n in ("mmproj", "mtp-", "imatrix"))


def test_the_voice_is_sent_as_a_wav_file():
    samples = np.sin(np.linspace(0, 100, 16000)).astype(np.float32) * 0.5
    message = heard_message(samples)
    part = message["content"][0]
    assert part["type"] == "input_audio" and part["input_audio"]["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (16000, 1, 16000)
    assert wav_base64(samples) == part["input_audio"]["data"]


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
        "realtime1-fr", "realtime1-fr-light", "realtime1-mini-thinker"]
    for model in family:  # one folder: they share the audio encoder
        assert model.runtime == AUDIO_LLAMA_TAG and model.folder == FOLDER
        assert model.paths[1] == ENCODER
    for platform in install.LLAMA:
        assert platform in install.LLAMA_AUDIO  # every variant has its audio runtime


async def speak(c, fixture="wake_clock.wav"):
    await c.session.handle({"type": "session.start", "session": SESSION})
    speech = load_16k(FIXTURES / fixture)
    silence = np.zeros(16000, dtype=np.float32)
    pcm = (np.concatenate([silence, speech, silence]) * 32767).astype("<i2").tobytes()
    for i in range(0, len(pcm), 2560):
        await c.session.handle({"type": "session.input_audio.append",
                                "audio": base64.b64encode(pcm[i:i + 2560]).decode()})
    await c.wait_turn()


async def test_a_brain_that_hears_gets_the_voice_and_keeps_the_transcript(client):  # noqa: F811
    c = client([[ToolCall("x", "clock__read", "{}")], "Il est quatorze heures cinq."])
    c.session.s.hears_audio = True
    await speak(c)
    first, _ = c.chat.calls[0]
    part = first[-1]["content"][0]
    assert first[-1]["role"] == "user" and part["type"] == "input_audio"
    assert len(base64.b64decode(part["input_audio"]["data"])) > 16000  # about a second or more
    # The second round (after the tool) still answers that voice; the history keeps the text.
    second, _ = c.chat.calls[1]
    assert second[-3]["content"][0]["type"] == "input_audio"
    assert c.session.history[-1].messages[0] == {"role": "user",
                                                 "content": "Cornelius, quelle heure est-il ?"}
    # Cornelius still receives the transcript.
    assert c.of("session.input_transcript.delta")[0]["delta"] == "Cornelius, quelle heure est-il ?"


async def test_a_brain_that_reads_gets_the_transcript(client):  # noqa: F811
    c = client(["Il est quatorze heures cinq."])
    await speak(c)
    first, _ = c.chat.calls[0]
    user = [m for m in first if m["role"] == "user"][-1]
    assert isinstance(user["content"], str) and user["content"].startswith("Cornelius")


async def test_a_typed_request_is_never_sent_as_audio(client):  # noqa: F811
    c = client(["D'accord."])
    c.session.s.hears_audio = True
    await c.session.handle({"type": "session.start", "session": SESSION})
    await c.session.on_user_text("Allume le salon.")
    await c.wait_turn()
    first, _ = c.chat.calls[0]
    user = [m for m in first if m["role"] == "user"][-1]
    assert isinstance(user["content"], str)


async def test_the_brain_is_asked_before_the_transcript_and_only_once(client, caplog):  # noqa: F811
    caplog.set_level(logging.INFO, logger="localive.live")
    c = client(["Il est quatorze heures cinq."])
    c.session.s.hears_audio = True
    await speak(c)
    assert len(c.chat.calls) == 1  # the early request was adopted, not sent twice
    first, _ = c.chat.calls[0]
    assert first[-1]["content"][0]["type"] == "input_audio"
    assert "réponse anticipée" in caplog.text
    assert c.session.history[-1].messages[0]["content"] == "Cornelius, quelle heure est-il ?"


async def test_an_early_request_without_a_usable_transcript_is_dropped(client):  # noqa: F811
    c = client(["Jamais dit."], heard="")
    c.session.s.hears_audio = True
    await c.session.handle({"type": "session.start", "session": SESSION})
    speech = load_16k(FIXTURES / "wake_clock.wav")
    silence = np.zeros(16000, dtype=np.float32)
    pcm = (np.concatenate([silence, speech, silence]) * 32767).astype("<i2").tobytes()
    for i in range(0, len(pcm), 2560):
        await c.session.handle({"type": "session.input_audio.append",
                                "audio": base64.b64encode(pcm[i:i + 2560]).decode()})
    for _ in range(100):
        if c.chat.calls:
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.3)
    assert c.session._reply is None  # nothing heard: no reply
    early = c.session._early
    assert early is None or early.task.done()
    assert not c.tts.texts


async def test_a_request_that_differs_cancels_the_early_one(client):  # noqa: F811
    c = client(["D'accord."])
    c.session.s.hears_audio = True
    await c.session.handle({"type": "session.start", "session": SESSION})
    early_audio = np.zeros(16000, dtype=np.float32)
    c.session._start_early(early_audio, unfinished=False)
    early = c.session._early
    await c.session.on_user_text("Allume le salon.")  # typed: no voice, another request
    await c.wait_turn()
    assert early.task.cancelled() or early.task.done()
    assert c.session._early is None
    user = [m for m in c.chat.calls[-1][0] if m["role"] == "user"][-1]
    assert user["content"] == "Allume le salon."


async def test_with_smart_turn_the_brain_starts_at_the_end_of_turn_check(client, caplog):  # noqa: F811
    from tests.test_live import FakeTurn

    caplog.set_level(logging.INFO, logger="localive.live")
    c = client(["Il est quatorze heures cinq."], turn=FakeTurn(0.95))
    c.session.s.hears_audio = True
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
    c.session.s.hears_audio = True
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
    assert c.session._early is None  # the check said "not finished": request cancelled
    assert c.session._reply is None


def test_the_page_knows_which_models_hear(config):
    touch(config, "models/Qwen/q.gguf")
    page = settings.schema(config)
    assert page["hearing_models"] == [MODEL]
    brain = next(g for g in page["groups"] if g["id"] == "brain")
    model = next(s for s in brain["settings"] if s["key"] == "brain.model")
    assert model["choice_labels"][MODEL].endswith("entend la voix")
    assert not model["choice_labels"]["models/Qwen/q.gguf"].endswith("entend la voix")
    kept = {s["key"] for s in brain["settings"] if s["hearing"]}
    assert {"brain.model", "llm.temperature", "llm.max_tokens"} <= kept
    assert not kept & {"brain.backend", "brain.reasoning_level", "routing.enabled",
                       "brain.external_model", "llm.lmstudio_reasoning"}


async def test_a_brain_that_hears_skips_the_tool_router(client):  # noqa: F811
    c = client(["D'accord."])
    c.session.config.routing.enabled = True
    c.session.s.hears_audio = True
    many = [{"type": "function", "name": f"tool_{i}__run", "description": "x" * 600,
             "parameters": {"type": "object", "properties": {}}} for i in range(8)]
    session = {**SESSION, "delegation": {"type": "responses", "responses": {
        "instructions": "", "tools": many}}}
    await c.session.handle({"type": "session.start", "session": session})
    assert c.session._route_tools is False
    assert c.session.s.routed_prefix is False


def test_an_encoder_belongs_to_its_own_model_in_a_shared_folder(tmp_path):
    from localive.engines import audio_encoders

    folder = tmp_path / "models/decision"
    folder.mkdir(parents=True)
    for name in ("Qwen3.5-0.8B-Q8_0.gguf", "d1-Omni-2B-Q8_0.gguf", "mmproj-d1-Omni-2B-Q8_0.gguf"):
        (folder / name).touch()
    assert audio_encoders(folder / "Qwen3.5-0.8B-Q8_0.gguf") == []
    assert [p.name for p in audio_encoders(folder / "d1-Omni-2B-Q8_0.gguf")] == [
        "mmproj-d1-Omni-2B-Q8_0.gguf"]
    alone = tmp_path / "models/gemma"
    alone.mkdir(parents=True)
    for name in ("gemma-4-E4B-it-Q4_K_M.gguf", "mmproj-F16.gguf"):
        (alone / name).touch()
    assert audio_encoders(alone / "gemma-4-E4B-it-Q4_K_M.gguf")  # generic name: its folder
