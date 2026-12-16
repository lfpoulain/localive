"""Optional, ordered transcription for the client. Never controls a voice turn."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING

from .microphone import is_echo, strip_echo_prefix
from .playback import RATE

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
        self.since = 0
        self.skip_start = -1
        self.state = "off"

    def configure(self, enabled: bool) -> None:
        if enabled == (self.worker is not None):
            return
        if self.worker:
            self.worker.cancel()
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

    def submit(self, utterance: Utterance) -> None:
        if self.worker is None or self.worker.done() or self.state == "unavailable":
            return
        if utterance.start == self.skip_start or utterance.end <= self.since:
            return
        # VAD may retain a little pre-roll from before consent. Never forward that audio.
        if utterance.start < self.since:
            utterance = replace(
                utterance, start=self.since, audio=utterance.audio[self.since - utterance.start :]
            )
        try:
            self.queue.put_nowait(utterance)
        except asyncio.QueueFull:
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
                    await self.session.send({
                        "type": "session.input_transcript.delta",
                        "turn_id": utterance.timings.get("turn_id"),
                        "item_id": "item_" + uuid.uuid4().hex[:16],
                        "delta": text,
                        "start_ms": utterance.start * 1000 // RATE,
                        "end_ms": utterance.end * 1000 // RATE,
                        "memory_only": True,
                    })
            except Exception as exc:
                if self.worker is not asyncio.current_task() or self.session.closed:
                    return
                log.warning("Transcription impossible (%s)", type(exc).__name__)
                await self.session.warn("asr_failed", "Transcription de la demande indisponible.")
            finally:
                del utterance
