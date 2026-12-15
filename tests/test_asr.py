import asyncio
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from localive.asr import Transcriber, clean
from localive.config import Config


@pytest.mark.parametrize(
    "text",
    [
        "Active les sous-titres.",
        "Que veut dire abonnez-vous en anglais ?",
        "Explique ce qu'est amara.org.",
        "Traduis thanks for watching en français.",
        "Merci d'avoir regardé mon problème, maintenant explique-moi.",
    ],
)
def test_boilerplate_words_do_not_erase_real_requests(text):
    assert clean(text) == text


@pytest.mark.parametrize(
    "text",
    ["Merci d'avoir regardé cette vidéo !", "Abonnez-vous.", "Thanks for watching!", "..."],
)
def test_standalone_boilerplate_and_empty_speech_are_filtered(text):
    assert clean(text) == ""


async def test_two_sessions_load_and_warm_one_engine_on_its_worker(monkeypatch):
    seen = []

    class Engine:
        def __enter__(self):
            seen.append(("load", threading.get_ident()))

        def __exit__(self, *_args):
            seen.append(("unload", threading.get_ident()))

        def transcribe(self, **kwargs):
            seen.append(("decode", threading.get_ident()))
            return {"text": "Bonjour."}

    monkeypatch.setitem(sys.modules, "moondream", SimpleNamespace(photon=lambda *_: Engine()))
    engine = Transcriber(Config())
    assert not engine.loaded and not seen
    try:
        await asyncio.gather(engine.start(), engine.start())
        assert engine.loaded
        assert (await engine.transcribe(np.zeros(16000))).text == "Bonjour."
    finally:
        await engine.aclose()
    assert [name for name, _ in seen] == ["load", "decode", "decode", "unload"]
    assert len({worker for _, worker in seen}) == 1
    assert seen[0][1] != threading.get_ident()


def test_close_waits_for_native_inference_without_unloading_a_running_model():
    entered = threading.Event()
    release = threading.Event()
    unloaded = threading.Event()

    class SlowSpeech:
        def transcribe(self, **kwargs):
            entered.set()
            assert release.wait(timeout=2)
            assert not unloaded.is_set()
            return {"text": "Bonjour."}

        def __exit__(self, *args):
            unloaded.set()

    transcriber = Transcriber(Config())
    transcriber._speech = SlowSpeech()
    future = transcriber._executor.submit(transcriber._run, np.zeros(512, np.float32))
    try:
        assert entered.wait(timeout=2)
        transcriber.close()
        transcriber.close()  # teardown can be requested twice
        assert not unloaded.is_set()
    finally:
        release.set()
        transcriber.close()
    assert future.result(timeout=2).text == "Bonjour."
    assert unloaded.wait(timeout=2)
