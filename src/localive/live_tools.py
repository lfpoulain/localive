"""Live tool schemas, delegation events, hosted search and pending client calls."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import search
from .llm import ToolCall
from .playback import Sentence
from .tool_speech import (
    spoken_tool_result,
)

if TYPE_CHECKING:
    from .live import LiveSession

log = logging.getLogger("localive.live")

TOOL_OUTPUT_LIMIT = 6_000  # characters of one tool result kept in the conversation


def _tool_content(output: str) -> str:
    """A huge tool result (search pages, memory dump) must not fill the context window."""
    if len(output) <= TOOL_OUTPUT_LIMIT:
        return output
    return output[:TOOL_OUTPUT_LIMIT] + " … [résultat tronqué]"


def event_id() -> str:
    return "event_" + uuid.uuid4().hex[:20]


def _nullable(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type")
    if kind == "null" or (isinstance(kind, list) and "null" in kind):
        return True
    return any(
        _nullable(item)
        for key in ("anyOf", "oneOf")
        if isinstance(options := schema.get(key), list)
        for item in options
    )


def null_fields(parameters: Any) -> list[str]:
    """Required parameters that accept null (OpenAI strict schemas require every key)."""
    if not isinstance(parameters, dict) or not isinstance(parameters.get("properties"), dict):
        return []
    required = parameters.get("required")
    properties = parameters["properties"]
    if not isinstance(required, list):
        return []
    return [k for k in required if isinstance(k, str) and _nullable(properties.get(k))]


def _relaxed(parameters: dict[str, Any]) -> dict[str, Any]:
    """Let the model leave out the null-able keys: writing ``"time": null`` for each one costs
    20-25 generated tokens per call (1.5 s on an integrated GPU). ``fill_nulls`` restores them."""
    nulls = null_fields(parameters)
    if not nulls:
        return parameters
    return {**parameters, "required": [k for k in parameters["required"] if k not in nulls]}


def fill_nulls(arguments: str, nulls: list[str]) -> str:
    """Put back the null-able keys the model left out, as Cornelius validates every key."""
    if not nulls:
        return arguments
    try:
        values = json.loads(arguments or "{}")
    except ValueError:
        return arguments
    if not isinstance(values, dict) or all(k in values for k in nulls):
        return arguments
    return json.dumps({**values, **{k: None for k in nulls if k not in values}},
                      ensure_ascii=False)  # fmt: skip


def tool_nulls(raw_tools: Any) -> dict[str, list[str]]:
    """Tool name -> its null-able required keys (see ``fill_nulls``)."""
    found = {}
    for raw in raw_tools if isinstance(raw_tools, list) else []:
        if isinstance(raw, dict) and raw.get("name"):
            nulls = null_fields(raw.get("parameters"))
            if nulls:
                found[str(raw["name"])] = nulls
    return found


# Cornelius writes the current time into a tool description (« Nous sommes mardi 10
# novembre 2026 à 17:03, heure du foyer. »). Keep it out of the cached tool list.
# The current time accompanies each reply instead.
_CLOCK_SENTENCE = re.compile(r"\s*Nous sommes [^.]*?\b\d{1,2}[:h]\d{2}\b[^.]*\.")


def stable_description(text: str) -> tuple[str, bool]:
    """``text`` without the current-time sentence, and whether there was one."""
    stable, count = _CLOCK_SENTENCE.subn("", text)
    return stable, bool(count)


def tools_tell_time(raw_tools: Any) -> bool:
    """Whether a tool description carried the current time (then each reply gives it)."""
    return any(
        isinstance(raw, dict) and stable_description(str(raw.get("description") or ""))[1]
        for raw in (raw_tools if isinstance(raw_tools, list) else [])
    )


def chat_tools(raw_tools: Any) -> list[dict[str, Any]]:
    """Live/Responses function tools -> chat-completions tools (web_search is dropped)."""
    tools = []
    for raw in raw_tools if isinstance(raw_tools, list) else []:
        if not isinstance(raw, dict) or raw.get("type") != "function" or not raw.get("name"):
            continue
        parameters = raw.get("parameters")
        if isinstance(parameters, dict):
            parameters = _relaxed(parameters)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(raw["name"]),
                    "description": stable_description(str(raw.get("description") or ""))[0][:2000],
                    "parameters": parameters if isinstance(parameters, dict) else {
                        "type": "object", "properties": {}},
                },
            }
        )  # fmt: skip
    return tools


@dataclass
class Turn:
    messages: list[dict[str, Any]] = field(default_factory=list)
    summary_call_id: str = field(default="", init=False, repr=False, compare=False)
    spoken_summary: str = field(default="", init=False, repr=False, compare=False)
    speech: list[Sentence] = field(default_factory=list, repr=False, compare=False)
    pending_tools: dict[str, asyncio.Future[str]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def add_tool_result(self, call_id: str, fallback: str) -> dict[str, Any]:
        """Retain results already received, including when another call in the batch was cut."""
        future = self.pending_tools.get(call_id)
        content = fallback
        if future is not None and future.done():
            content = future.result()
            del self.pending_tools[call_id]
        message = {"role": "tool", "tool_call_id": call_id, "content": _tool_content(content)}
        self.messages.append(message)
        return message


class ResponseDelegation:
    """One Live delegation to the reasoning backend, with one response per model round."""

    def __init__(self, session: LiveSession) -> None:
        self.session = session
        self.id = "deleg_" + uuid.uuid4().hex[:16]
        self.response_id = ""
        self._sequence = 0
        self._output_count = 0

    async def begin_response(self, *, first: bool = False) -> None:
        self.response_id = "resp_" + uuid.uuid4().hex[:16]
        self._sequence = self._output_count = 0
        if first:
            offset = round((time.monotonic() - self.session.output.started) * 1000)
            await self.session.send(
                {
                    "type": "session.delegation.created",
                    "offset_ms": max(0, offset),
                    "delegation": {
                        "type": "delegation",
                        "id": self.id,
                        "target": "responses",
                        "response_id": self.response_id,
                    },
                    "delegation_id": self.id,  # also understood by older Localive clients
                }
            )
        await self.report("in_progress")

    def next_output(self) -> int:
        index = self._output_count
        self._output_count += 1
        return index

    async def emit(self, event: dict[str, Any]) -> None:
        event["sequence_number"] = self._sequence
        self._sequence += 1
        if "response" not in event:
            event["response_id"] = self.response_id
        await self.session.send(
            {
                "type": "response.event",
                "delegation_id": self.id,
                "event": event,
            }
        )

    async def report(self, status: str) -> None:
        if self.response_id:
            event = "created" if status == "in_progress" else status
            await self.emit(
                {
                    "type": f"response.{event}",
                    "response": {
                        "object": "response",
                        "id": self.response_id,
                        "status": status,
                        "instructions": None,
                        "tools": [],
                        "output": [],
                    },
                }
            )
            if status != "in_progress":
                self.response_id = ""


class ToolExchange:
    def __init__(self, session: LiveSession) -> None:
        self.session = session

    def receive(self, call_id: str, output: Any) -> None:
        for turn in reversed(self.session.history):
            waiter = turn.pending_tools.get(call_id)
            if waiter is None:
                continue
            if waiter.done():
                return
            if call_id == turn.summary_call_id:
                turn.spoken_summary = spoken_tool_result(output)
                turn.summary_call_id = ""
            content = _tool_content(output if isinstance(output, str) else json.dumps(output))
            waiter.set_result(content)
            # An interrupted or timed-out call already has a placeholder in this turn.
            for message in reversed(turn.messages):
                if message.get("tool_call_id") == call_id:
                    message["content"] = content
                    del turn.pending_tools[call_id]
                    log.info(
                        "Résultat tardif reçu pour %s dans la session %s", call_id, self.session.id
                    )
                    break
            return

    def settle_interrupted(self) -> None:
        """A reply cut while Cornelius ran a tool: say so, so the model does not redo it."""
        turn = self.session._reply_turn
        if turn is None:
            return
        answered = {m.get("tool_call_id") for m in turn.messages if m.get("role") == "tool"}
        for message in list(turn.messages):
            for call in message.get("tool_calls") or []:
                if call["id"] not in answered:
                    answered.add(call["id"])
                    turn.add_tool_result(
                        call["id"],
                        json.dumps(
                            {
                                "status": "inconnu",
                                "note": "réponse interrompue par l'utilisateur ; "
                                "l'action a peut-être déjà été exécutée",
                            },
                            ensure_ascii=False,
                        ),
                    )

    def is_local(self, name: str) -> bool:
        return self.session.web_search and name == "web_search"

    async def web_search(self, delegation: ResponseDelegation, call: ToolCall) -> dict[str, str]:
        """Run ``web_search`` here, and show it to Cornelius like OpenAI's hosted tool."""
        item_id = "ws_" + uuid.uuid4().hex[:16]

        try:
            query = str(json.loads(call.arguments or "{}").get("query") or "").strip()
        except (json.JSONDecodeError, AttributeError):
            query = ""
        if not query:
            return {call.id: json.dumps({"error": "Requête vide."})}
        log.debug("Web search: %s", query)
        index = delegation.next_output()
        search_item = {
            "type": "web_search_call",
            "id": item_id,
            "status": "in_progress",
            "action": {"type": "search", "query": query},
        }
        await delegation.emit(
            {"type": "response.output_item.added", "output_index": index, "item": search_item}
        )
        await delegation.emit(
            {
                "type": "response.web_search_call.in_progress",
                "output_index": index,
                "item_id": item_id,
            }
        )
        await delegation.emit(
            {
                "type": "response.web_search_call.searching",
                "output_index": index,
                "item_id": item_id,
            }
        )
        try:
            async with asyncio.timeout(self.session.config.search.timeout_s):
                if self.session.s.search_manager:
                    await self.session.s.search_manager.wait_ready(self.session.s.http)
                results = await search.searxng(
                    self.session.s.http, self.session.config.search, query
                )
        except (search.SearchError, TimeoutError) as exc:
            detail = str(exc) or "Le délai maximal de recherche web a été atteint."
            await self.session.warn("web_search_failed", detail)
            results = []
            output = json.dumps({"error": "Recherche web indisponible."}, ensure_ascii=False)
        else:
            output = json.dumps(
                {"query": query, "results": [r.__dict__ for r in results]
                 or "Aucun résultat."},
                ensure_ascii=False,
            )  # fmt: skip
        await delegation.emit(
            {
                "type": "response.web_search_call.completed",
                "output_index": index,
                "item_id": item_id,
            }
        )
        await delegation.emit(
            {
                "type": "response.output_item.done",
                "output_index": index,
                "item": {**search_item, "status": "completed"},
            }
        )
        sources = [{"url": r.url, "title": r.title} for r in results if r.url][:5]
        if sources:  # Cornelius shows them as the sources of the turn's cards
            annotations = [{"type": "url_citation", **s} for s in sources]
            await delegation.emit(
                {
                    "type": "response.output_item.done",
                    "output_index": delegation.next_output(),
                    "item": {
                        "type": "message",
                        "id": "msg_" + uuid.uuid4().hex[:16],
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "", "annotations": annotations}
                        ],
                    },
                }
            )
        log.info("Web search: %d results", len(results))
        return {call.id: output}

    async def send_tool_calls(
        self, turn: Turn, delegation: ResponseDelegation, calls: list[ToolCall]
    ) -> list[asyncio.Future[str]]:
        """Register the waiters before publishing the calls to the client."""
        loop = asyncio.get_running_loop()
        waiters: list[asyncio.Future[str]] = []
        for call in calls:
            call_id = call.id
            future: asyncio.Future[str] = loop.create_future()
            turn.pending_tools[call_id] = future
            waiters.append(future)
            arguments = fill_nulls(
                call.arguments or "{}", self.session.tool_nulls.get(call.name, [])
            )
            log.info("Appel de %s [%s]", call.name, call_id)
            log.debug("Arguments de %s : %s", call.name, arguments)
            await delegation.emit(
                {
                    "type": "response.output_item.done",
                    "output_index": delegation.next_output(),
                    "item": {
                        "type": "function_call",
                        "id": "fc_" + call_id[5:],
                        "call_id": call_id,
                        "name": call.name,
                        "arguments": arguments,
                        "status": "completed",
                    },
                }
            )
        return waiters

    async def wait_tool_results(
        self, calls: list[ToolCall], waiters: list[asyncio.Future[str]]
    ) -> dict[str, str]:
        results: dict[str, str] = {}
        done, _ = await asyncio.wait(waiters, timeout=self.session.config.llm.tool_timeout_s)
        for future, call in zip(waiters, calls, strict=True):
            output = (
                future.result()
                if future in done
                else json.dumps({"error": "Pas de réponse de l'outil (délai dépassé)."})
            )
            log.debug("Résultat de %s : %s", call.name, output[:200])
            results[call.id] = output
        return results
