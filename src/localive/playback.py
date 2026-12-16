"""Paced output, sentence synthesis, transcript timing and echo reference."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from .audio import Resampler, b64encode, float_to_pcm16
from .text import speakable
from .tts import TTS_RATE, TtsError

if TYPE_CHECKING:
    from .live import LiveSession

log = logging.getLogger("localive.live")

RATE = 16000
FRAME = 640  # 40 ms output frames
LEAD_S = 0.12  # how far ahead of real time output is sent
MAX_QUEUED_AUDIO_S = 1.2  # start one more sentence only below this playback lead

Send = Callable[[dict[str, Any]], Awaitable[None]]


class AudioSink(Protocol):
    """Where paced 16 kHz output frames go when they do not travel as JSON events."""

    def push(self, frame: np.ndarray) -> None: ...

    def clear(self) -> None: ...

    @property
    def speech_pending(self) -> bool: ...


class Output:
    """Real-time paced 16 kHz output: audio when there is some, silence otherwise.

    Every chunk carries the id of the sentence it belongs to, so a reply can be cut *after
    the sentence being said* (``drop_after``) instead of mid-word, and the volume can be
    lowered while the user talks over it (``duck``).
    """

    def __init__(
        self,
        send: Send,
        on_frame: Callable[[np.ndarray], None] | None = None,
        sink: AudioSink | None = None,
        on_sentence_audio: Callable[[int, int, float], None] | None = None,
    ) -> None:
        self.send = send
        self.on_frame = on_frame  # sees every frame sent (echo canceller reference)
        self.on_sentence_audio = on_sentence_audio
        # WebRTC: frames go to a media track instead of session.output_audio.delta events
        self.sink = sink
        self.queue: deque[tuple[np.ndarray, int]] = deque()
        self.queued = 0  # samples waiting
        self.sent = 0  # samples sent since the session started
        self.started = time.monotonic()
        self.last_audible = 0.0  # monotonic time when the last audible sample will be played
        self.playing = -1  # id of the sentence being played
        self.gain = 1.0
        self.target_gain = 1.0
        self.sentence_started: asyncio.Queue[tuple[int, int]] = asyncio.Queue()  # (id, sample)
        self._space = asyncio.Event()

    @property
    def position(self) -> int:
        """Session-timeline sample index where newly queued audio will start playing."""
        return self.sent + self.queued

    @property
    def busy(self) -> bool:
        return self.queued > 0

    @property
    def playing_audio(self) -> bool:
        # A WebRTC track can start later than our clock (ICE negotiation), or fall behind.
        return (
            self.busy
            or time.monotonic() < self.last_audible
            or (self.sink is not None and self.sink.speech_pending)
        )

    def push(self, samples: np.ndarray, sentence: int = -1) -> None:
        if len(samples):
            self.queue.append((samples.astype(np.float32), sentence))
            self.queued += len(samples)

    def clear(self) -> None:
        self.queue.clear()
        self.queued = 0
        self._space.set()
        if self.sink is not None:
            self.sink.clear()  # a hard stop also drops what the media track has buffered

    def drop_after(self, sentence: int) -> None:
        """Forget queued audio of every sentence after ``sentence`` (the one being said)."""
        kept = deque(item for item in self.queue if item[1] <= sentence)
        self.queue = kept
        self.queued = sum(len(samples) for samples, _ in kept)
        self._space.set()

    async def wait_for_space(self, limit: int) -> None:
        while self.queued >= limit:
            self._space.clear()
            await self._space.wait()

    def duck(self, level: float) -> None:
        """Target volume (1.0: normal). Going down is fast (~80 ms), coming back up ~300 ms."""
        self.target_gain = max(0.0, min(1.0, level))

    def _take(self, count: int) -> tuple[np.ndarray, bool]:
        out = np.zeros(count, dtype=np.float32)
        filled = 0
        while filled < count and self.queue:
            head, sentence = self.queue[0]
            if sentence != self.playing:
                self.playing = sentence
                self.sentence_started.put_nowait((sentence, self.sent + filled))
            take = min(count - filled, len(head))
            out[filled : filled + take] = head[:take]
            filled += take
            if self.on_sentence_audio is not None:
                self.on_sentence_audio(sentence, take, self.started + (self.sent + filled) / RATE)
            if take == len(head):
                self.queue.popleft()
            else:
                self.queue[0] = (head[take:], sentence)
        self.queued -= filled
        self._space.set()
        if filled and (self.gain != 1.0 or self.target_gain != 1.0):
            # ~200 ms ramp towards the target volume, no clicks.
            step = self.target_gain - self.gain
            end = self.gain + (max(-0.45, step) if step < 0 else min(0.12, step))
            out *= np.linspace(self.gain, end, count, dtype=np.float32)
            self.gain = end
        elif not filled:
            self.gain = self.target_gain
        return out, filled > 0

    async def run(self) -> None:
        while True:
            due = (time.monotonic() - self.started + LEAD_S) * RATE
            # A stalled event loop or slow socket must not replay seconds of stale silence
            # in a burst. Advance the timeline, retaining speech for normal paced playback.
            skipped = max(0, int((due - self.sent - LEAD_S * RATE - FRAME) // FRAME))
            self.sent += skipped * FRAME
            while self.sent < due:
                frame, audible = self._take(FRAME)
                if self.on_frame is not None:
                    self.on_frame(frame)
                self.sent += FRAME
                if audible:
                    self.last_audible = self.started + self.sent / RATE
                if self.sink is not None:
                    self.sink.push(frame)
                    continue
                await self.send(
                    {
                        "type": "session.output_audio.delta",
                        "delta": b64encode(float_to_pcm16(frame)),
                    }
                )
            await asyncio.sleep(0.02)


class SilenceTrimmer:
    """Phonon pads each sentence with ~140 ms of silence before and ~650 ms after: between two
    sentences that is an 800 ms hole. Keep ``edge_ms`` at each edge; pauses inside the sentence
    (commas) are kept up to ``pause_ms``. Streaming-friendly: quiet samples are held back and
    released only once speech follows them, or trimmed by ``finish``."""

    def __init__(self, edge_ms: int = 120, pause_ms: int = 500, level: float = 0.02) -> None:
        self.edge = edge_ms * RATE // 1000
        self.pause = pause_ms * RATE // 1000
        self.level = level
        self.started = False
        self.held = np.zeros(0, dtype=np.float32)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        loud = np.nonzero(np.abs(audio) > self.level)[0]
        if not len(loud):
            if self.started:
                self.held = np.concatenate([self.held, audio])[: self.pause]
            return np.zeros(0, dtype=np.float32)
        if not self.started:
            self.started = True
            audio = audio[max(0, loud[0] - self.edge) :]
            loud = np.nonzero(np.abs(audio) > self.level)[0]
        out = np.concatenate([self.held, audio[: loud[-1] + 1]])
        self.held = audio[loud[-1] + 1 :][: self.pause]
        return out

    def finish(self) -> np.ndarray:
        tail, self.held = self.held[: self.edge], np.zeros(0, dtype=np.float32)
        return tail


@dataclass
class Sentence:
    text: str
    reply: int  # id of the reply that produced it
    samples: int = 0  # 16 kHz samples synthesized so far
    done: bool = False  # synthesis finished (or dropped)
    dropped: bool = False
    sent_samples: int = 0
    last_sample_at: float = 0.0
    wait_notice: bool = False

    def fully_played(self, now: float) -> bool:
        return (
            self.done
            and self.samples > 0
            and self.sent_samples == self.samples
            and self.last_sample_at <= now
        )


class Playback:
    def __init__(self, session: LiveSession) -> None:
        self.session = session
        self.transcripts: set[asyncio.Task] = set()
        self.sentences: dict[int, Sentence] = {}
        self.queue: asyncio.Queue[int] = asyncio.Queue()
        self._sentence_ids = 0
        self.synthesizing = -1  # sentence being synthesized
        self._synthesized = asyncio.Condition()
        self.spoken_recent = ""  # recent assistant text, for echo detection

    # --------------------------------------------------------------- speech
    def enqueue(self, text: str, reply: int, *, wait_notice: bool = False) -> int:
        if not wait_notice and (notice := self.sentences.get(self.session._turn.get("notice_id"))):
            if not notice.samples:
                notice.dropped = True
        self._sentence_ids += 1
        sid = self._sentence_ids
        sentence = self.sentences[sid] = Sentence(text, reply, wait_notice=wait_notice)
        if self.session._reply_turn is not None and not wait_notice:
            self.session._reply_turn.speech.append(sentence)
        self.queue.put_nowait(sid)
        return sid

    def track_sentence_audio(self, sid: int, count: int, end_at: float) -> None:
        if (sentence := self.sentences.get(sid)) is not None:
            sentence.sent_samples += count
            sentence.last_sample_at = end_at

    async def wait_synthesized(self, sids: list[int]) -> None:
        """Wait until these sentences are synthesized (queued for playback) or dropped."""
        async with self._synthesized:
            await self._synthesized.wait_for(
                lambda: all(self.sentences[s].done or self.sentences[s].dropped for s in sids)
            )

    async def synthesize(self) -> None:
        """One sentence at a time: Phonon -> 16 kHz -> the paced output, tagged by sentence."""
        language = self.session.config.voice.language
        while True:
            sid = await self.queue.get()
            sentence = self.sentences.get(sid)
            if sentence is None or sentence.dropped:
                await self._mark_done(sentence)
                continue
            prepared = speakable(sentence.text, language)
            if not re.search(r"\w", prepared):
                await self._mark_done(sentence)
                continue
            # Wait BETWEEN sentences, before acquiring Phonon's shared native engine.
            # Waiting mid-synthesis holds its lock for the playback duration and starves
            # other sessions. The output is bounded to this lead plus one sentence.
            await self.session.output.wait_for_space(int(MAX_QUEUED_AUDIO_S * RATE))
            if sentence.dropped:
                await self._mark_done(sentence)
                continue
            self.synthesizing = sid
            if sentence.reply == self.session._reply_id and not sentence.wait_notice:
                self.session._mark("first_sentence")  # handed to Phonon
            resampler = Resampler(TTS_RATE, RATE)
            trim = SilenceTrimmer()
            try:
                async with contextlib.aclosing(
                    self.session.s.tts.stream(prepared, self.session.voice)
                ) as stream:
                    async for chunk in stream:
                        if sentence.dropped:
                            break
                        audio = trim(resampler(chunk))
                        if not len(audio):
                            continue
                        if (
                            sentence.reply == self.session._reply_id
                            and not sentence.wait_notice
                            and not self.session._reply_spoke
                        ):
                            ready_at = self.session._mark("first_audio")
                            self.session._log_first_audio(sentence.reply, ready_at)
                            self.session._reply_spoke = True
                        if sentence.reply == self.session._reply_id and (
                            self.session.state != "speaking"
                            or self.session._state_interjection != sentence.wait_notice
                        ):
                            await self.session.set_state(
                                "speaking", interjection=sentence.wait_notice
                            )
                            if sentence.dropped:
                                break
                        self.session.output.push(audio, sid)
                        if (
                            sentence.wait_notice
                            and not sentence.samples
                            and sentence.reply == self.session._reply_id
                            and "speech_end" in self.session._turn
                        ):
                            delay_ms = (time.monotonic() - self.session._turn["speech_end"]) * 1000
                            log.info(
                                "%s tour %d · interjection prête %.0f ms après la fin de parole",
                                self.session.id,
                                sentence.reply,
                                delay_ms,
                            )
                        sentence.samples += len(audio)
                if not sentence.dropped and len(tail := trim.finish()):
                    self.session.output.push(tail, sid)
                    sentence.samples += len(tail)
            except TtsError as exc:
                await self.session.warn("engine_unavailable", str(exc))
            finally:
                self.synthesizing = -1
                await self._mark_done(sentence)

    async def _mark_done(self, sentence: Sentence | None) -> None:
        if sentence is not None:
            sentence.done = True
        async with self._synthesized:
            self._synthesized.notify_all()

    async def follow(self) -> None:
        """When a sentence starts playing: it is now *said* (transcript, echo, context)."""
        while True:
            sid, position = await self.session.output.sentence_started.get()
            sentence = self.sentences.get(sid)
            if sentence is None or sentence.dropped:
                continue
            # Both forms: the written one ("14 °C") and the spoken one ("quatorze degrés"),
            # which is what the microphone hears back.
            heard_back = speakable(sentence.text, self.session.config.voice.language)
            self.spoken_recent = (self.spoken_recent + " " + sentence.text + " " + heard_back)[
                -1600:
            ]
            if sentence.reply == self.session._reply_id and not sentence.wait_notice:
                self.session._reply_said = (self.session._reply_said + " " + sentence.text).strip()
            task = asyncio.create_task(self._send_transcript(sentence, position))
            self.transcripts.add(task)
            task.add_done_callback(self.transcripts.discard)

    async def _send_transcript(self, sentence: Sentence, position: int) -> None:
        """Timestamps need the sentence length: wait until Phonon has finished it."""
        async with self._synthesized:
            await self._synthesized.wait_for(lambda: sentence.done or sentence.dropped)
        await self.session.send(
            {
                "type": "session.output_transcript.delta",
                "turn_id": sentence.reply,
                "interjection": sentence.wait_notice,
                "item_id": "item_" + uuid.uuid4().hex[:16],
                "delta": sentence.text + " ",
                "start_ms": position * 1000 // RATE,
                "end_ms": (position + sentence.samples) * 1000 // RATE,
            }
        )
        # A fast LLM may enqueue 50+ sentences while only the first is being played.
        # Never purge that reply's unsynthesized sentences or its synthesis waiter's ids.
        cutoff = max(self.sentences, default=0) - 50
        for old in [
            sid
            for sid, entry in self.sentences.items()
            if sid < cutoff
            and entry.reply != self.session._reply_id
            and (
                entry.dropped
                or entry.fully_played(time.monotonic())
                or (entry.done and not entry.samples)
            )
        ]:
            del self.sentences[old]
