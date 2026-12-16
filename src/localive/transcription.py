"""Optional client transcription. An independent check may veto a device command."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING

from .home_control import Intent, intent
from .microphone import is_echo, is_stop, strip_echo_prefix
from .playback import RATE
from .spoken_facts import date_question

if TYPE_CHECKING:
    from .live import LiveSession
    from .microphone import Utterance

log = logging.getLogger("localive.live")


class Transcription:
    def __init__(self, session: LiveSession) -> None:
        self.session = session
        self.worker: asyncio.Task | None = None
        self.tasks: set[asyncio.Task] = set()
        self.queue: asyncio.Queue[Utterance] = asyncio.Queue(4)
        # No text, audio or previous turn is retained for command verification.
        self._check: asyncio.Future[Intent] | None = None
        self._turn_id = None
        self._short_interruption = False
        self._date_question = False
        self._stop = False
        self.since = 0
        self.skip_start = -1
        self.state = "off"

    def configure(self, enabled: bool) -> None:
        if enabled == (self.worker is not None):
            return
        if self.worker:
            self.worker.cancel()
            self._resolve(self._turn_id, Intent(blocked=True))
            self._check = None
            self.worker = None
            self.state = "off"
            while not self.queue.empty():
                self.queue.get_nowait()
            return
        segmenter = self.session.mic.segmenter
        self.since = segmenter.input_position if segmenter else 0
        self.skip_start = segmenter.utterance_start if segmenter else -1
        self.state = "loading"
        self.worker = asyncio.create_task(self._run())
        self.tasks.add(self.worker)
        self.worker.add_done_callback(self.tasks.discard)

    def _resolve(self, turn_id: float | None, result: Intent) -> None:
        if self._check and turn_id == self._turn_id and not self._check.done():
            self._check.set_result(result)

    async def command_intent(self, turn_id: int) -> Intent:
        pending = self._check
        if not pending or self._turn_id != turn_id:
            return Intent()
        # The model and Parakeet run in parallel. Only writes wait for a late verdict.
        done, _ = await asyncio.wait([pending], timeout=0.6)
        if not done or pending is not self._check:
            return Intent(blocked=True)
        return pending.result()

    def asks_date(self, turn_id: int) -> bool:
        return self._check is not None and turn_id == self._turn_id and self._date_question

    async def stop_requested(self, turn_id: int) -> bool:
        # Playback has already stopped. Give a short isolated "stop" a chance to end
        # silently, without holding up a longer follow-up or starting an ASR engine.
        pending = self._check
        if not (pending and self._turn_id == turn_id and self._short_interruption):
            return False
        await asyncio.wait([pending], timeout=0.18)
        return pending is self._check and self._stop

    def submit(self, utterance: Utterance) -> None:
        self._resolve(self._turn_id, Intent(blocked=True))
        self._turn_id = utterance.timings.get("turn_id")
        self._stop = False
        self._date_question = False
        self._short_interruption = utterance.interrupted and len(utterance.audio) <= 1.5 * RATE
        self._check = None
        if self.worker and self._turn_id is not None:
            self._check = asyncio.get_running_loop().create_future()
        if (self.worker is None or self.worker.done() or self.state == "unavailable"
                or utterance.start == self.skip_start or utterance.end <= self.since):
            self._resolve(self._turn_id, Intent(blocked=True))
            return
        # VAD may retain a little pre-roll from before consent. Never forward that audio.
        if utterance.start < self.since:
            utterance = replace(
                utterance, start=self.since, audio=utterance.audio[self.since - utterance.start :]
            )
        try:
            self.queue.put_nowait(utterance)
        except asyncio.QueueFull:
            self._resolve(self._turn_id, Intent(blocked=True))
            # Never backpressure the microphone or enqueue an unbounded number of WAVs.
            log.warning("Parakeet en retard, transcription de mémoire ignorée")

    async def _run(self) -> None:
        engine = self.session.s.transcriber
        try:
            if engine is None:
                raise RuntimeError("No transcriber")
            await engine.start()
        except Exception as exc:
            if self.worker is not asyncio.current_task():
                return
            self.state = "unavailable"
            self._resolve(self._turn_id, Intent(blocked=True))
            while not self.queue.empty():
                self.queue.get_nowait()
            log.warning("Démarrage de Parakeet impossible (%s)", type(exc).__name__)
            await self.session.warn("asr_unavailable", "Parakeet indisponible pour la mémoire.")
            return
        if self.worker is not asyncio.current_task():
            return
        self.state = "active"
        while self.worker is asyncio.current_task() and not self.session.closed:
            utterance = await self.queue.get()
            try:
                transcript = await engine.transcribe(utterance.audio)
                if self.worker is not asyncio.current_task() or self.session.closed:
                    return
                # Only this turn's metrics can be enriched. A late result never delays
                # their publication or changes the origin for the next turn.
                utterance.timings["asr_ms"] = transcript.latency_s * 1000
                text = transcript.text.strip()
                if utterance.echo_reference:
                    if is_echo(text, utterance.echo_reference):
                        continue
                    text = strip_echo_prefix(text, utterance.echo_reference)
                if text:
                    if self._turn_id == utterance.timings.get("turn_id"):
                        self._stop = self._short_interruption and is_stop(text)
                        self._date_question = date_question(text)
                    verification = Intent(blocked=True) if is_stop(text) else intent(text)
                    self._resolve(utterance.timings.get("turn_id"), verification)
                    checked = utterance.interrupted and bool(utterance.echo_reference)
                    await self.session.send({
                        "type": "session.input_transcript.delta",
                        "turn_id": utterance.timings.get("turn_id"),
                        "item_id": "item_" + uuid.uuid4().hex[:16],
                        "delta": text,
                        "start_ms": utterance.start * 1000 // RATE,
                        "end_ms": utterance.end * 1000 // RATE,
                        "memory_only": True,
                        **({"overlap_checked": True} if checked else {}),
                    })
            except Exception as exc:
                if self.worker is not asyncio.current_task() or self.session.closed:
                    return
                log.warning("Transcription impossible (%s)", type(exc).__name__)
                await self.session.warn("asr_failed", "Transcription de la demande indisponible.")
            finally:
                self._resolve(utterance.timings.get("turn_id"), Intent(blocked=True))
                del utterance
