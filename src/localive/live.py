"""One OpenAI-Live-compatible voice session, as consumed by Cornelius.

Client -> server events: ``session.start``, ``session.input_audio.append``,
``session.update``, ``session.instructions.append``, ``session.commentary.append``,
``session.thinking.append``, ``response.item.create`` (function outputs),
``response.create`` and ``session.close``.

Server -> client events: ``session.started``, ``session.output_audio.delta``
(PCM16 16 kHz, paced in real time, silence included), ``session.input_transcript.delta``,
``session.output_transcript.delta``, ``response.event`` envelopes for tool calls,
``session.thinking.appended``, ``voice.user_turn``, ``voice.state``, ``voice.interrupted``,
``voice.turn_completed``, ``voice.provider_warning`` and ``session.closed``.

Pipeline: microphone PCM -> Silero VAD -> Realtime1 (audio, tools) ->
sentence chunks -> Phonon TTS -> 24->16 kHz -> paced output.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import numpy as np

from . import search
from .asr import Transcriber
from .audio import b64decode, pcm16_to_float
from .config import Config
from .echo import EchoCanceller, EchoPool
from .live_tools import ToolExchange, Turn, chat_tools, event_id, tool_nulls, tools_tell_time
from .llm import ChatClient, LlmError
from .microphone import Microphone, Utterance, is_goodbye, is_stop
from .playback import AudioSink, Output, Playback, Send
from .replies import END_TOOL, UNFINISHED_NOTE, Replies
from .searxng import SearxngManager
from .tool_speech import (
    TOOL_WAIT_NOTICE,
)
from .transcription import Transcription
from .tts import Synthesizer, TtsError
from .turn import SmartTurn
from .vad import Segmenter
from .vocabulary import DeviceNames, device_vocabularies

log = logging.getLogger("localive.live")

CAMERA_LIMIT = 16_000
WAIT_NOTICES = (
    "Un instant.",
    "Voyons voir.",
    "Je regarde ça.",
    "Juste un moment.",
    "Je réfléchis.",
    "Alors, voyons ça.",
    "Je prends un instant.",
    "Je prépare ma réponse.",
    "Un petit instant.",
    "Je me penche là-dessus.",
    "Une seconde.",
    "Ça me prend un petit moment.",
)


@dataclass
class Services:
    config: Config
    http: aiohttp.ClientSession | None
    transcriber: Transcriber | None
    chat: ChatClient
    tts: Synthesizer
    make_segmenter: Callable[[], Segmenter]
    turn: SmartTurn | None = None  # semantic end of turn (None: silence only)
    echo: EchoPool | None = None  # trained echo cancellers shared across sessions
    search_manager: SearxngManager | None = None
    # Open conversations, not transport connections. WebRTC and WebSocket share these services.
    conversations: set[LiveSession] = field(default_factory=set, init=False, repr=False)

    def set_active(self, session: LiveSession, active: bool) -> None:
        shared = len(self.conversations) > 1
        if active:
            self.conversations.add(session)
        else:
            self.conversations.discard(session)
        if shared != (len(self.conversations) > 1):
            for current in self.conversations:
                current.sync_microphone()


NEW_NOTE = (
    "Tu répondais à une autre demande ; la personne passe à autre chose. Réponds seulement à "
    "cette nouvelle demande, sans revenir sur l'ancienne."
)
MERGE_NOTE = (
    "La personne complète ou corrige sa demande précédente (« {previous} »). Tiens compte des "
    "actions déjà faites ci-dessus et ne les refais pas sans raison."
)
ANNOUNCE_NOTE = (
    "L'application te transmet maintenant ceci : « {content} ». Si c'est une information, "
    "dis-la brièvement à la personne. Si c'est une consigne (saluer, prévenir…), applique-la "
    "sans la répéter ni la commenter. Une ou deux phrases courtes."
)


class LiveSession:
    def __init__(self, services: Services, send: Send, audio_sink: AudioSink | None = None) -> None:
        self.s = services
        self.config = services.config
        self._raw_send = send
        self._send_lock = asyncio.Lock()
        self.id = "sess_local_" + uuid.uuid4().hex[:16]
        self.created = time.time()
        self.started = False
        self.closed = False
        self.voice = self.config.voice.default
        self.brain = self.config.llm.model
        self.metrics = False  # opt-in: session.start {"localive": {"metrics": true}}
        self.end_on_goodbye = self.config.turn.end_on_goodbye
        self._client_wait = False
        self._solo_override = False
        self._state_interjection = False  # voice.state "speaking" is a wait notice
        self._reported_mic: str | None = None
        self._turn: dict[str, float] = {}  # timings of the current turn (monotonic seconds)
        self.base_instructions = ""
        self.delegation_instructions = ""
        self.persistent: list[str] = []
        self.camera: list[str] = []
        self.tools: list[dict[str, Any]] = []
        self._use_device_vocabulary = self.config.asr.device_vocabulary
        self._device_names: dict[str, DeviceNames] = {}
        self.tool_nulls: dict[str, list[str]] = {}
        self.clock_in_note = False  # a tool description gave the time: each reply does
        self.web_search = False
        self.history: list[Turn] = []
        self.echo = services.echo.acquire() if services.echo else EchoCanceller(self.config)
        self.mic = Microphone(self)
        self.transcription = Transcription(self)
        self.speech = Playback(self)
        self.exchange = ToolExchange(self)
        self.replies = Replies(self)
        self.output = Output(
            self._send_audio, self.echo.far_end, audio_sink, self.speech.track_sentence_audio
        )
        self.muted = False  # session.input_audio.mute: microphone audio is ignored
        self._tasks: list[asyncio.Task] = []
        # Replies: an LLM task produces sentences; one speaker task turns them into audio.
        self._reply: asyncio.Task | None = None
        self._reply_id = 0
        self._reply_spoke = False  # the current reply produced audio
        self.last_audio_latency_ms: int | None = None
        self._reply_turn: Turn | None = None
        self._reply_user_text = ""
        self._reply_said = ""  # what the current reply has actually said (played)
        self._wait_notices: list[str] = []
        self._last_wait_notice = ""
        self._announcements: deque[str] = deque()
        self._reply_sentences: list[int] = []
        self._reply_written = True  # the LLM has finished writing the current reply
        self._state = ""
        self._state_sent_at = 0.0
        self._turn_open = False  # a reply ran and its end has not been announced yet
        self._speech_epoch = 0  # invalidates a wait notice or direct tool summary

    # ------------------------------------------------------------ plumbing
    async def send(self, event: dict[str, Any]) -> None:
        if self.closed and event.get("type") != "session.closed":
            return
        event.setdefault("event_id", event_id())
        async with self._send_lock:
            with contextlib.suppress(ConnectionError, RuntimeError):
                await self._raw_send(event)

    async def _send_audio(self, event: dict[str, Any]) -> None:
        await self.send(event)

    @property
    def state(self) -> str:
        return self._state or "starting"

    async def set_state(self, state: str, *, interjection: bool = False) -> None:
        now = time.monotonic()
        interjection = interjection and state == "speaking"
        if (
            state != self._state
            or self.microphone != self._reported_mic
            or interjection != self._state_interjection
            or (state == "thinking" and now - self._state_sent_at >= 1)
        ):
            self._state = state
            self.sync_microphone()
            self._state_interjection = interjection
            self._state_sent_at = now
            self._reported_mic = self.microphone
            event: dict[str, Any] = {
                "type": "voice.state", "state": state, "microphone": self._reported_mic,
            }
            if state == "speaking":
                # A wait notice ("Je cherche ça…") is not the reply: the request is still running.
                event["interjection"] = interjection
            await self.send(event)

    @property
    def client_controls_wait(self) -> bool:
        # Old clients sent false by default. Only an explicit solo request can override the
        # server, and never while another conversation is open.
        active = self.s.conversations
        return self._solo_override and len(active) == 1 and self in active

    @property
    def wait_for_reply(self) -> bool:
        if self.client_controls_wait:
            return self._client_wait
        return self.config.turn.wait_for_reply or self._client_wait

    @property
    def microphone(self) -> str:
        return "muted" if self.muted else "held" if self.mic.held else "open"

    def sync_microphone(self) -> None:
        """Switch immediately when either participant changes the interruption policy."""
        self.mic.hold(self.wait_for_reply and self._turn_open)

    async def on_audio(self, samples: np.ndarray) -> None:
        await self.mic.on_audio(samples)

    async def warn(self, code: str, message: str) -> None:
        log.warning("%s: %s", code, message)
        await self.send(
            {"type": "voice.provider_warning", "error": {"code": code, "message": message}}
        )

    @property
    def speaking(self) -> bool:
        return self.output.busy or (self._reply is not None and not self._reply.done())

    # --------------------------------------------------------------- events
    async def handle(self, event: dict[str, Any]) -> None:
        if self.closed:
            return
        kind = event.get("type")
        if kind == "session.input_audio.append":
            if self.started and not self.muted and isinstance(event.get("audio"), str):
                await self.on_audio(pcm16_to_float(b64decode(event["audio"])))
        elif kind in ("session.input_audio.mute", "session.input_audio.unmute"):
            self.muted = kind.endswith(".mute")
            await self.send({"type": "session.input_audio.muted" if self.muted
                             else "session.input_audio.unmuted",
                             "client_event_id": event.get("event_id")})  # fmt: skip
        elif kind == "session.start":
            await self.start(event.get("session") or {})
        elif kind == "response.item.create":
            item = event.get("item") or {}
            if item.get("type") == "function_call_output":
                self.exchange.receive(str(item.get("call_id")), item.get("output"))
        elif kind == "response.create":
            pass  # the reply continues on its own once every function output has arrived
        elif kind == "session.update":
            self.configure(event.get("session") or {}, update=True)
            await self.send({"type": "session.updated"})
        elif kind == "session.instructions.append":
            if isinstance(event.get("content"), str):
                self.persistent.append(event["content"])
        elif kind == "session.commentary.append":
            if isinstance(event.get("content"), str):
                await self.announce(event["content"])
        elif kind == "session.thinking.append":
            content = event.get("content")
            if isinstance(content, str) and len(content) <= CAMERA_LIMIT:
                self.camera.append(content)
                while sum(len(c) for c in self.camera) > CAMERA_LIMIT:
                    self.camera.pop(0)
            await self.send(
                {"type": "session.thinking.appended", "client_event_id": event.get("event_id")}
            )
        elif kind == "session.close":
            await self.close("close_requested")
        else:
            log.debug("Ignored client event %s", kind)

    def configure(self, session: dict[str, Any], *, update: bool = False) -> None:
        if not update:
            self._use_device_vocabulary = self.config.asr.device_vocabulary
        if isinstance(session.get("instructions"), str):
            self.base_instructions = session["instructions"]
        delegation = (session.get("delegation") or {}).get("responses") or {}
        if isinstance(delegation.get("instructions"), str):
            self.delegation_instructions = delegation["instructions"]
        options = session.get("localive") if isinstance(session.get("localive"), dict) else {}
        if not update or isinstance(options.get("transcription"), bool):
            self.transcription.configure(options.get("transcription", self.config.asr.enabled))
        self.metrics = bool(options.get("metrics", self.metrics))
        if isinstance(options.get("end_on_goodbye"), bool):
            self.end_on_goodbye = options["end_on_goodbye"]
        if isinstance(options.get("wait_for_reply"), bool):
            self._client_wait = options["wait_for_reply"]
            if not update or "wait_for_reply_scope" in options:
                self._solo_override = options.get("wait_for_reply_scope") == "solo"
            self.sync_microphone()
        if "tools" in delegation or "tools" in session:
            raw = delegation.get("tools", session.get("tools"))
            if self._use_device_vocabulary:
                self._device_names = device_vocabularies(raw if isinstance(raw, list) else [])
            self.tools = chat_tools(raw)
            self.tool_nulls = tool_nulls(raw)
            self.clock_in_note = tools_tell_time(raw)
            hosted = any(isinstance(t, dict) and t.get("type") == "web_search" for t in raw or [])
            self.web_search = (
                hosted and self.config.search.engine != "off" and self.s.http is not None
            )
            if self.web_search:
                self.tools.append(search.TOOL)
                if self.s.search_manager:
                    self.s.search_manager.start(self.s.http)
        if not update or "end_on_goodbye" in options or "tools" in delegation or "tools" in session:
            self.tools = [t for t in self.tools if t is not END_TOOL]
            if self.end_on_goodbye and not any(
                t["function"]["name"] in ("conversation__end", "localive__end") for t in self.tools
            ):
                self.tools.append(END_TOOL)
        voice = ((session.get("audio") or {}).get("output") or {}).get("voice")
        if not update or voice:
            self.voice = self.config.gender(voice)

    async def start(self, session: dict[str, Any]) -> None:
        if self.started or self.closed:
            return
        self.configure(session)
        self.mic.start()
        self.started = True
        self.s.set_active(self, True)
        self.output.started = time.monotonic()
        await self.send(
            {
                "type": "session.started",
                "session": {"id": self.id, "object": "live.session", "model": "localive"},
            }
        )
        log.info("Session %s started (%d tools, voice %s)", self.id, len(self.tools), self.voice)
        self._tasks += [
            asyncio.create_task(self.output.run()),
            asyncio.create_task(self.speech.synthesize()),
            asyncio.create_task(self.speech.follow()),
            asyncio.create_task(self.mic.dispatch()),
            asyncio.create_task(self._watch_turns()),
            asyncio.create_task(self.replies.warm_up()),
        ]
        await self.set_state("listening")
        if isinstance(session.get("welcome_message"), str) and session["welcome_message"].strip():
            self._begin(lambda: self._say(session["welcome_message"].strip()))
        elif isinstance(session.get("welcome_instructions"), str):
            note = session["welcome_instructions"]
            self._begin(lambda: self.replies.respond(None, system_note=note))

    async def close(self, reason: str) -> None:
        if self.closed:
            return
        self.closed = True
        self.s.set_active(self, False)
        self.transcription.configure(False)
        current = asyncio.current_task()
        owned = [
            *self._tasks,
            *self.speech.transcripts,
            *self.replies.pending,
            self._reply,
            *self.transcription.tasks,
            self.mic.turn_task,
        ]
        tasks = [t for t in owned if t is not None and t is not current]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for turn in self.history:
            turn.pending_tools.clear()
        self.output.clear()
        if self.s.echo is not None:
            self.s.echo.release(self.echo)
        log.info("Session %s closed (%s)", self.id, reason)
        await self.send({"type": "session.closed", "reason": reason})

    async def interrupt(self) -> None:
        """Hard stop: silence now (used for "stop" and when nothing has been said yet)."""
        self.replies.cancel_prefill()
        task, self._reply = self._reply, None
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self.exchange.settle_interrupted()
        now = time.monotonic()
        for turn in self.history:
            # A follow-up can already be generating while the previous turn is still playing.
            if turn is self._reply_turn or any(
                not s.dropped and not s.fully_played(now) for s in turn.speech
            ):
                said = " ".join(
                    s.text for s in turn.speech if not s.dropped and s.fully_played(now)
                )
                self._record_spoken(turn, said)
                if turn is self._reply_turn:
                    self._reply_said = said
        for sentence in self.speech.sentences.values():
            if not sentence.fully_played(now):
                sentence.dropped = True
        audible = self.output.busy
        self.output.clear()
        self.mic.duck(False)
        if audible or self._reply_spoke:
            await self.send({"type": "voice.interrupted"})
        await self.set_state("listening")

    async def finish_sentence(self) -> str:
        """Soft stop: let the sentence being said end, drop the rest. Returns what was said."""
        self.replies.cancel_prefill()
        task, self._reply = self._reply, None
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self.exchange.settle_interrupted()
        current = self.output.playing
        if self.output.queue:  # the next chunk to play: its sentence is the one being said
            current = max(current, self.output.queue[0][1])
        for sid, sentence in self.speech.sentences.items():
            if sid > current:
                sentence.dropped = True
        self.output.drop_after(current)
        self.mic.duck(False)
        # What this reply has said once the current sentence ends (it may not have started yet).
        said = " ".join(
            s.text for sid, s in sorted(self.speech.sentences.items())
            if s.reply == self._reply_id and sid <= current and not s.dropped and not s.wait_notice
        )  # fmt: skip
        if self._reply_turn is not None:
            self._record_spoken(self._reply_turn, said)
        return said

    @staticmethod
    def _record_spoken(turn: Turn, said: str) -> None:
        """Replace generated prose while retaining every tool call and its result."""
        turn.messages[:] = [
            m for m in turn.messages if m["role"] != "assistant" or m.get("tool_calls")
        ]
        for message in turn.messages:
            if message.get("tool_calls"):
                message["content"] = ""
        if said:
            turn.messages.append({"role": "assistant", "content": said})

    async def on_user_audio(self, utterance: Utterance) -> None:
        """A committed voice turn can immediately speak or call tools, independently of ASR."""
        if self.closed or self.mic.held:
            return
        note = UNFINISHED_NOTE if utterance.unfinished else None
        utterance.interrupted = self.output.busy
        if self.speaking:
            # Keep the actual earlier voice and any executed tools in the conversation.
            await self.interrupt()
        self.mic.duck(False)
        utterance.timings.update(
            speech_end=utterance.heard_at, silence_ms=utterance.waited_ms, endpoint=time.monotonic()
        )
        self._begin(
            lambda: self.replies.respond(None, system_note=note, audio=utterance.audio),
            utterance.timings,
        )
        utterance.timings["turn_id"] = self._reply_id
        self.transcription.submit(utterance)
        await self.send({
            "type": "voice.user_turn", "turn_id": self._reply_id,
            "silence_ms": utterance.waited_ms, "microphone": self.microphone,
        })

    async def on_user_text(
        self,
        text: str,
        unfinished: bool = False,
        *,
        during_reply: bool = False,
        timings: dict[str, float] | None = None,
    ) -> None:
        if self.closed or self.mic.held:
            return
        self._speech_epoch += 1
        if self.end_on_goodbye and is_goodbye(text, self.config.turn.assistant_name):
            self.replies.cancel_early()
            await self.close("user_goodbye")
            return
        running = self._reply is not None and not self._reply.done()
        if is_stop(text):
            self.replies.cancel_early()
            if running or self.output.busy:
                await self.interrupt()
            return
        if not (running or self.output.busy or during_reply):
            self.mic.duck(False)
            note = UNFINISHED_NOTE if unfinished else None
            self._begin(lambda: self.replies.respond(text, system_note=note), timings)
            return
        if not self._reply_spoke and not self.output.busy:
            previous = self._reply_user_text
            turn = self._reply_turn
            await self.interrupt()
            if not running:
                self._begin(lambda: self.replies.respond(text), timings)
                return
            did_something = turn is not None and any(m.get("role") == "tool" for m in turn.messages)
            if turn is not None and not did_something and turn in self.history:
                self.history.remove(turn)  # nothing done yet: ask again, as one request
                self._begin(lambda: self.replies.respond(f"{previous} {text}".strip()), timings)
            else:
                note = MERGE_NOTE.format(previous=previous)
                self._begin(lambda: self.replies.respond(text, system_note=note), timings)
            return
        await self.finish_sentence()
        self._begin(lambda: self.replies.respond(text, system_note=NEW_NOTE), timings)

    async def announce(self, content: str) -> None:
        """Commentary from Cornelius (e.g. an agent finished): say it when idle."""
        if content.strip():
            self._announcements.append(ANNOUNCE_NOTE.format(content=content.strip()[:1000]))
            self._start_announcement()

    def _start_announcement(self) -> None:
        if (
            self._announcements
            and self.started
            and not self.closed
            and not self._turn_open
            and self.state != "thinking"
            and not (self.mic.segmenter and self.mic.segmenter.speaking)
        ):
            note = self._announcements.popleft()
            self._begin(lambda: self.replies.respond(None, system_note=note))

    # -------------------------------------------------------------- replies
    def _begin(
        self, generate: Callable[[], Awaitable[None]], timings: dict[str, float] | None = None
    ) -> None:
        # A new utterance may cancel this task before its first tick. Create the inner
        # coroutine only once it can actually be awaited.
        self._turn = timings if timings is not None else {}
        self._reply_written = True  # _respond sets it to False while the LLM writes
        self._reply_turn = None
        self._reply_user_text = ""
        self._reply_sentences = []
        self._reply_id += 1
        self._reply_spoke = False
        self._reply_said = ""
        self._turn_open = True
        self.sync_microphone()
        self._reply = asyncio.create_task(self._run_reply(generate))

    async def _run_reply(self, generate: Callable[[], Awaitable[None]]) -> None:
        try:
            await generate()
        except asyncio.CancelledError:
            raise
        except (LlmError, TtsError) as exc:
            await self.warn("engine_unavailable", str(exc))
            if isinstance(exc, LlmError) and self.mic.held and not self._reply_sentences:
                notice = "Je n’ai pas pu obtenir de réponse du modèle."
                self._reply_written = True
                if self._reply_turn is not None:
                    self._reply_turn.messages.append({"role": "assistant", "content": notice})
                self._reply_sentences.append(self.speech.enqueue(notice, self._reply_id))
                await self.speech.wait_synthesized(self._reply_sentences)
        except Exception as exc:  # noqa: BLE001
            log.exception("Reply failed")
            await self.warn("reply_failed", str(exc))

    def _next_wait_notice(self) -> str:
        if not self._wait_notices:
            self._wait_notices = list(WAIT_NOTICES)
            random.shuffle(self._wait_notices)
            if self._wait_notices[-1] == self._last_wait_notice:
                self._wait_notices.reverse()
        self._last_wait_notice = self._wait_notices.pop()
        return self._last_wait_notice

    async def _watch_turns(self) -> None:
        """Announce the end of a turn once the reply is done *and* fully played."""
        while True:
            await asyncio.sleep(0.05)
            # A change in the admin UI can pause or reopen the microphone mid-sentence.
            if self._reported_mic != self.microphone and self._state:
                await self.set_state(self._state, interjection=self._state_interjection)
            if self.mic.ducked_at and time.monotonic() - self.mic.ducked_at > 6.0:
                self.mic.duck(False)  # nothing came of it: full voice again
            if not self._turn_open:
                self._start_announcement()
                continue
            reply_done = self._reply is None or self._reply.done()
            if (
                not reply_done
                and self._turn.get("notice_epoch") == self._speech_epoch
                and time.monotonic() >= self._turn["notice_due"]
            ):
                del self._turn["notice_epoch"]
                if (
                    self.config.voice.wait_notice
                    and not self._reply_sentences
                    and not self._reply_written
                    and not self.output.busy
                    and self.mic.utterances.empty()
                    and not (self.mic.segmenter and self.mic.segmenter.speaking)
                ):
                    pending = self._reply_turn and any(
                        not f.done() for f in self._reply_turn.pending_tools.values()
                    )
                    notice = TOOL_WAIT_NOTICE if pending else self._next_wait_notice()
                    self._turn["notice_id"] = self.speech.enqueue(
                        notice, self._reply_id, wait_notice=True
                    )
            waiting_after_speech = (
                self.state == "speaking"
                and not self._reply_written
                and not self.output.busy
                and self.speech.synthesizing < 0
                and time.monotonic() >= self.output.last_audible
            )
            if not reply_done and (self.state == "thinking" or waiting_after_speech):
                # Cornelius expires voice.state after 1.2 s while waiting for the first audio.
                await self.set_state("thinking")
            if (
                reply_done
                and self.speech.queue.empty()
                and self.speech.synthesizing < 0
                and not self.output.playing_audio
            ):
                self._turn_open = False
                self.sync_microphone()
                timings = self._turn
                self.mic.duck(False)
                await self.set_state("listening")
                await self.send({"type": "voice.turn_completed"})
                await self._report_turn(timings)

    def _mark(self, name: str) -> float:
        return self._turn.setdefault(name, time.monotonic())

    def _mark_model_output(self, requested_at: float) -> None:
        if "first_token" not in self._turn:
            first = self._mark("first_token")
            self._turn["model_first_output_ms"] = round((first - requested_at) * 1000)

    def _log_first_audio(self, reply: int, ready_at: float) -> None:
        turn = self._turn
        if "speech_end" not in turn:
            return
        self.last_audio_latency_ms = round((ready_at - turn["speech_end"]) * 1000)
        stages = []
        if "model_first_output_ms" in turn:
            stages.append(f"premier texte/appel du cerveau {turn['model_first_output_ms']:.0f} ms")
        log.info(
            "%s tour %d · premier audio prêt %.0f ms après la fin de parole%s",
            self.id,
            reply,
            (ready_at - turn["speech_end"]) * 1000,
            " · " + " · ".join(stages) if stages else "",
        )

    async def _report_turn(self, turn: dict[str, float]) -> None:
        """Timings requested by the client, without audio, text or tool payloads."""
        if not self.metrics or not turn:
            return
        origin = turn.get("endpoint") or turn.get("reply")

        def since(name: str) -> int | None:
            return round((turn[name] - origin) * 1000) if name in turn and origin else None

        await self.send({
            "type": "localive.turn",
            "turn_id": turn.get("turn_id"),
            "smart_turn_score": turn.get("smart_turn_score"),
            "smart_turn_ms": turn.get("smart_turn_ms"),
            "early_ms": turn.get("early_ms"),
            "asr_ms": round(turn["asr_ms"]) if "asr_ms" in turn else None,
            "endpoint_ms": round((turn["endpoint"] - turn["speech_end"]) * 1000)
            if "endpoint" in turn and "speech_end" in turn else None,
            "first_token_ms": since("first_token"),
            "model_first_output_ms": turn.get("model_first_output_ms"),
            "first_sentence_ms": since("first_sentence"),
            "first_audio_ms": since("first_audio"),
            "audio_ready_latency_ms": round((turn["first_audio"] - turn["speech_end"]) * 1000)
            if "first_audio" in turn and "speech_end" in turn else None,
            "tools_pre_ms": round(turn.get("tools_pre_ms", 0)),
            "silence_ms": round(turn.get("silence_ms", 0)),
            "tools_ms": round(turn.get("tools_ms", 0)),
            "selected_tools": int(turn.get("selected_tools", 0)),
            "available_tools": int(turn.get("available_tools", 0)),
            "tools": int(turn.get("tools", 0)),
            "direct_tool_reply": bool(turn.get("direct_tool_reply")),
            "brain": self.brain,
        })  # fmt: skip

    async def _say(self, text: str, user_text: str | None = None) -> None:
        await self.set_state("thinking")
        turn = Turn()
        self._reply_turn = turn
        self._reply_user_text = user_text or ""
        if user_text:
            turn.messages.append({"role": "user", "content": user_text})
        turn.messages.append({"role": "assistant", "content": text})
        self.history.append(turn)
        await self.speech.wait_synthesized([self.speech.enqueue(text, self._reply_id)])
