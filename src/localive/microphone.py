"""Microphone gating, speech segmentation and dispatch of accepted audio turns."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .text import normalize
from .vad import Segmenter, VadEvent

if TYPE_CHECKING:
    from .live import LiveSession

log = logging.getLogger("localive.live")


def _ready(value: Any) -> asyncio.Future:
    future = asyncio.get_running_loop().create_future()
    future.set_result(value)
    return future


def _contains_word_sequence(words: list[str], reference: list[str]) -> bool:
    return bool(words) and any(
        words == reference[start : start + len(words)]
        for start in range(len(reference) - len(words) + 1)
    )


def _contains_echo_prefix(words: list[str], reference: list[str]) -> bool:
    if _contains_word_sequence(words, reference):
        return True
    if not any(len(word) > 3 for word in words):
        return False  # common short words alone cannot justify a fuzzy prefix cut
    # ASR may omit articles in a list: "une table, une chaise" -> "table, chaise".
    # Keep order and never skip content words or negations such as "non" / "pas".
    articles = {"un", "une", "le", "la", "les", "l", "de", "du", "des", "d"}
    for start, first in enumerate(reference):
        if first != words[0]:
            continue
        position = start + 1
        for word in words[1:]:
            while (
                position < len(reference)
                and reference[position] != word
                and reference[position] in articles
            ):
                position += 1
            if position == len(reference) or reference[position] != word:
                break
            position += 1
        else:
            return True
    return False


def is_echo(heard: str, spoken: str) -> bool:
    """Is ``heard`` mostly the assistant's own voice picked up by the microphone?

    Short fragments require a verbatim normalized phrase. Longer fragments compare content
    words, allowing common five-letter stems because ASR sometimes mangles word endings.
    """
    heard_words, spoken_words = normalize(heard), normalize(spoken)
    words = [w for w in heard_words if len(w) > 3]
    reference = {w for w in spoken_words if len(w) > 3}
    if not words or not reference:
        return False
    # One or two shared content words are too little evidence to discard a sentence:
    # "c'est bon merci" must not disappear just because the assistant said "merci".
    # Only discard a short fragment when it repeats the output verbatim.
    if len(words) <= 2:
        return _contains_word_sequence(heard_words, spoken_words)
    stems = {w[:5] for w in reference if len(w) >= 5}

    def known(word: str) -> bool:
        return word in reference or (len(word) >= 5 and word[:5] in stems)

    return sum(known(word) for word in words) / len(words) >= 0.6


_STOP_WORDS = {
    "stop", "chut", "silence", "arrete", "arretes", "tais", "toi", "attends", "attend", "ca",
    "suffit", "cornelius", "bon", "ok", "merci", "s", "il", "te", "plait", "stp", "non",
}  # fmt: skip
_STOP_TRIGGERS = {"stop", "chut", "silence", "arrete", "arretes", "tais", "suffit"}


def is_stop(text: str) -> bool:
    """Recognize a spoken request to stop."""
    words = set(normalize(text))
    return words <= _STOP_WORDS and bool(words & _STOP_TRIGGERS)


_GOODBYE = re.compile(
    r"(?:(?:ok|okay|bon|bah|ben|allez|merci(?: beaucoup)?) )*"
    r"(?:au revoir|a bientot|a la prochaine|a plus tard|bonne (?:fin de journee|journee|soiree)|"
    r"c est bon merci(?: beaucoup)?|merci(?: beaucoup)? c est bon|"
    r"c est tout(?: pour (?:moi|aujourd hui|l instant))?|ce sera tout|"
    r"on (?:a fini|s arrete la|(?:va|peut) s arreter (?:la|ici))|"
    r"(?:on (?:peut|va) |tu peux |vous pouvez )?(?:arreter|terminer|fermer) "
    r"(?:la (?:session|conversation)|l appel)(?: c est bon)?|"
    r"je te laisse|je n ai plus de questions?|"
    r"(?:(?:tu peux|vous pouvez) )?raccroche[rz]?|"
    r"(?:termine|ferme|arrete) la conversation|fin de (?:la )?conversation|"
    r"goodbye|good bye|end (?:the|this) (?:call|conversation))"
    r"(?: (?:merci(?: beaucoup)?|bonne journee|bonne soiree|au revoir|s il te plait))*"
)


def is_goodbye(text: str, assistant_name: str) -> bool:
    phrase = " ".join(normalize(text))
    name = " ".join(normalize(assistant_name))
    phrase = phrase.removeprefix(name + " ").removesuffix(" " + name)
    return _GOODBYE.fullmatch(phrase) is not None


def strip_echo_prefix(heard: str, spoken: str) -> str:
    """Drop the assistant's own last words picked up before the user's sentence.

    "…table, chaise. Coupe la liste après trois mots." -> "Coupe la liste après trois mots."
    Only a leading sequence found in what it said is removed; at least one word is kept.
    """
    reference = normalize(spoken)
    tokens = heard.split()
    drop = 0
    prefix = []
    for index, token in enumerate(tokens[:-1], 1):
        prefix.extend(normalize(token))
        if not _contains_echo_prefix(prefix, reference):
            break
        drop = index
    # "et", "la", "de" are in everything it says: never end the cut on a short word, so
    # "…chaise. Et Nantes ?" keeps its "Et".
    while (
        drop
        and max(len(w) for w in normalize(tokens[drop - 1]) or [""]) <= 3
        and not tokens[drop - 1].endswith((".", "!", "?", ":", "…"))  # "…bien sûr. Coupe…"
    ):
        drop -= 1
    return " ".join(tokens[drop:]).strip() if drop else heard


@dataclass
class Utterance:
    """One audio request accepted by VAD and end-of-turn detection."""

    start: int
    end: int
    audio: np.ndarray
    heard_at: float
    waited_ms: float
    unfinished: bool
    echo_reference: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    interrupted: bool = False


@dataclass
class _PendingPause:
    start: int
    end: int
    voiced_ms: float
    timings: dict[str, float]
    speculating: bool = False


class Microphone:
    def __init__(self, session: LiveSession) -> None:
        self.session = session
        self.held = False
        self.segmenter: Segmenter | None = None
        self.utterances: asyncio.Queue[Utterance] = asyncio.Queue(16)
        # Listening while it talks.
        self._barge_utterance = -1  # utterance already checked for barge-in
        self.ducked_at = 0.0  # when the voice was lowered (0: not lowered)
        self._over_utterance = -1  # start of the utterance spoken over the assistant
        # End of turn.
        self.turn_task: asyncio.Task | None = None
        self._turn_key: tuple[int, int] = (-1, -1)  # (utterance, pause) already checked
        self._unfinished: _PendingPause | None = None

    def start(self) -> None:
        self.segmenter = self.session.s.make_segmenter()
        self.segmenter.set_silence(self._silence_limit)

    def hold(self, held: bool) -> None:
        if held == self.held:
            return
        self.held = held
        log.info("%s micro %s", self.session.id, "en pause" if held else "rouvert")
        if held:
            self._discard_pause()
            if self.segmenter:
                self.segmenter.reset()
            while not self.utterances.empty():
                self.utterances.get_nowait()
            if self.turn_task and not self.turn_task.done():
                self.turn_task.cancel()
            self.duck(False)

    async def on_audio(self, samples: np.ndarray) -> None:
        if self.session.closed:
            return
        segmenter = self.segmenter
        assert segmenter is not None
        # AEC3 + Silero stay on the event loop on purpose: 0.32 ms median, 0.63 ms p99 per
        # 40 ms chunk (Ryzen AI 9 HX 370, 9 Nov 2026). A thread would race with far_end()
        # (same native APM) and with the segmenter state the other tasks read.
        if self.held:
            # Keep timestamps and AEC cadence without giving the room to Silero or the ASR.
            if self.session.echo.enabled:
                samples, _ = self.session.echo.near_end(np.zeros_like(samples))
            segmenter.position += len(samples)
            return
        clean, raw = self.session.echo.near_end(samples)  # clean: the assistant's own voice removed
        if not len(clean):
            return
        kept = clean if self.session.config.echo.clean_transcription else raw
        talking = not self.session.wait_for_reply and (
            self.session.output.busy or time.monotonic() < self.session.output.last_audible + 0.8
        )
        if not segmenter.speaking:
            segmenter.extend = talking  # catch the first words masked by its own voice
        for event in segmenter.feed(clean, kept):
            if event.kind == "start":
                self.session._speech_epoch += 1
                over = talking
                self._over_utterance = event.start if over else -1
                # Speaking over it: a short request, and it is waiting. Do not wait 3 s for
                # the end of the sentence (Smart Turn is unreliable with its voice in the mic).
                # Only with echo cancellation: without it the mic is full of its own voice,
                # which a short limit would chop into fragments mistaken for the user.
                short = over and self.session.echo.enabled
                segmenter.set_silence(
                    self.session.config.turn.over_silence_ms if short else self._silence_limit
                )
            if event.kind == "start" and self.session.output.busy:
                self.duck(True, strong=False)  # a voice while it talks: lower at once
            elif event.kind == "end":
                # Only a pause at the very end of this exact audio range is still relevant.
                cached = self._unfinished
                if cached and (cached.start, cached.end) != (event.start, event.end):
                    self._discard_pause()
                    cached = None
                self._unfinished = None
                if event.audio is None:
                    log.info(
                        "Speech discarded: below %d ms of detected speech",
                        self.session.config.vad.min_speech_ms,
                    )
                    if self.ducked_at:
                        self.duck(False)  # too short to be speech: a click, a cough
                    continue
                await self._queue_utterance(
                    event, unfinished=cached is not None, timings=cached.timings if cached else None
                )
        if self._unfinished:
            self._check_pause(segmenter, self._unfinished)
        # Smart Turn checks the intonation at each pause.
        # Over the assistant's voice Smart Turn is not used (see _check_end_of_turn): wait for
        # a longer pause instead, so a short breath mid-sentence does not cut it.
        over = segmenter.speaking and segmenter.utterance_start == self._over_utterance
        check_ms = (
            self.session.config.turn.over_silence_ms if over else self.session.config.turn.check_ms
        )
        if (
            self.session.s.turn is not None
            and segmenter.speaking
            and segmenter.silence_ms >= check_ms
        ):
            key = (segmenter.utterance_start, segmenter.pauses)
            if key != self._turn_key and (self.turn_task is None or self.turn_task.done()):
                self._turn_key = key
                self.turn_task = asyncio.create_task(self._check_end_of_turn(key))
        # Speech while the assistant talks: listen attentively (lower the voice), decide.
        if (
            segmenter.speaking
            and self.session.output.busy
            and segmenter.voiced_ms >= self.session.config.vad.barge_in_ms
            and segmenter.utterance_start != self._barge_utterance
        ):
            self._barge_utterance = segmenter.utterance_start
            self.duck(True)

    @property
    def _silence_limit(self) -> int:
        turn = self.session.config.turn
        return (
            turn.max_silence_ms
            if self.session.s.turn is not None
            else self.session.config.vad.silence_ms
        )

    def _discard_pause(self) -> None:
        if self._unfinished and self._unfinished.speculating:
            self.session.replies.cancel_early()
        self._unfinished = None

    def _check_pause(self, segmenter: Segmenter, pause: _PendingPause) -> None:
        """Overlap inference with a long hesitation without accepting the turn early."""
        if segmenter.utterance_start != pause.start or segmenter.voiced_ms != pause.voiced_ms:
            self._discard_pause()
        elif (
            not pause.speculating
            and segmenter.silence_ms >= 1250
            and pause.voiced_ms >= self.session.config.vad.min_speech_ms
            and self.session.replies.may_answer_early(False)
        ):
            # No speech, transcription or tools before commitment. The reply adopts the
            # exact prompt only if the user really stops here, including the unfinished note.
            self.session.replies.start_early(
                segmenter.current_audio(trim_silence=True), unfinished=True
            )
            pause.speculating = True

    async def _queue_utterance(
        self, event: VadEvent, *, unfinished: bool = False, timings: dict[str, float] | None = None
    ) -> None:
        assert event.audio is not None
        recent = time.monotonic() < self.session.output.last_audible + 1.5
        if recent and self.session.echo.repeats_playback(event.audio):
            self.session.replies.cancel_early()
            self.duck(False)
            return
        self.session._speech_epoch += 1
        try:
            self.utterances.put_nowait(Utterance(
                start=event.start, end=event.end, audio=event.audio,
                heard_at=time.monotonic() - event.silence_ms / 1000,
                waited_ms=event.silence_ms, unfinished=unfinished,
                echo_reference=self.session.speech.spoken_recent if recent else "",
                timings=timings or {},
            ))
        except asyncio.QueueFull:
            await self.session.warn("audio_backlog", "Trop de demandes audio en attente.")

    async def _check_end_of_turn(self, key: tuple[int, int]) -> None:
        segmenter = self.segmenter
        audio = segmenter.current_audio(trim_silence=True)
        if not len(audio):
            return
        loop = asyncio.get_running_loop()
        # Smart Turn judges intonation: give it the voice without the assistant's echo.
        voiced_ms = segmenter.voiced_ms
        # Spoken over the assistant: the microphone mixes both voices and Smart Turn reads the
        # assistant's intonation ("not finished": a 3 s wait measured on every correction).
        # Use the longer silence threshold in that case.
        over = key[0] == self._over_utterance
        turn = (
            _ready((1.0, 0.0))
            if over
            else loop.run_in_executor(
                None, self.session.s.turn, segmenter.current_audio(clean=True)
            )
        )
        self.session.replies.cancel_early()
        if (
            voiced_ms >= self.session.config.vad.min_speech_ms
            and self.session.replies.may_answer_early(over)
        ):
            self.session.replies.start_early(audio, unfinished=False)
        try:
            probability, turn_ms = await turn
        except asyncio.CancelledError:
            self.session.replies.cancel_early()
            raise
        except Exception as exc:  # noqa: BLE001 - retain the ordinary silence fallback
            if segmenter.speaking and segmenter.utterance_start == key[0]:
                segmenter.set_silence(self.session.config.vad.silence_ms)
            self.session.replies.cancel_early()
            await self.session.warn("turn_detection_failed", str(exc))
            return
        still_paused = (
            segmenter.speaking
            and (segmenter.utterance_start, segmenter.pauses) == key
            and segmenter.silence_ms
            >= (
                self.session.config.turn.over_silence_ms
                if over
                else self.session.config.turn.check_ms
            )
            and segmenter.voiced_ms == voiced_ms
        )
        finished = probability >= self.session.config.turn.threshold
        log.debug("Smart Turn p=%.2f (%.0f ms)", probability, turn_ms)
        timings = {} if over else {"smart_turn_score": probability, "smart_turn_ms": turn_ms}
        if not still_paused or not finished:
            self.session.replies.cancel_early()
            if still_paused:
                self._unfinished = _PendingPause(key[0], key[0] + len(audio), voiced_ms, timings)
            return
        self._unfinished = None
        event = segmenter.end_now()
        if event is not None and event.audio is not None:
            await self._queue_utterance(event, timings=timings)
        else:
            self.session.replies.cancel_early()
            self.duck(False)

    def duck(self, on: bool, strong: bool = True) -> None:
        """Lower playback at the start of speech, then again after sustained voice."""
        vad = self.session.config.vad
        if not on:
            self.session.output.duck(1.0)
            self.ducked_at = 0.0
            return
        level = vad.duck_level if strong else vad.duck_early_level
        if not self.ducked_at or level < self.session.output.target_gain:
            self.session.output.duck(level)
        self.ducked_at = time.monotonic()

    async def dispatch(self) -> None:
        while not self.session.closed:
            utterance = await self.utterances.get()
            if self.held or self.session.closed:
                continue
            await self.session.on_user_audio(utterance)
