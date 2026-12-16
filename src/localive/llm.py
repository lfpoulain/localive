"""Streaming Realtime1 client for the loopback llama-server managed by Localive."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from .config import LlmConfig
from .tool_speech import model_tools

log = logging.getLogger(__name__)

# Diagnostic: while this file exists, every request to the brain is saved under
# .runtime/logs/prompts/ (conversations included: delete the folder afterwards).
DUMP_FLAG = Path(".runtime/dump-prompts")


def _dump(body: dict[str, Any]) -> None:
    if not DUMP_FLAG.exists():
        return
    folder = Path(".runtime/logs/prompts")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{time.strftime('%H%M%S')}-{time.perf_counter_ns() % 10**6:06d}.json"
        (folder / name).write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


class LlmError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str = ""


@dataclass
class Completion:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    truncated: bool = False


class ChatClient:
    def __init__(self, http: aiohttp.ClientSession, config: LlmConfig, *, port: int = 8081) -> None:
        self.http = http
        self.config = config
        self._local_endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.endpoint = self._local_endpoint
        self._streams = 0
        self._prefill: asyncio.Task | None = None

    async def prefill(self, messages: list[dict[str, Any]], tools: list[dict] | None) -> None:
        """Use only the idle loopback engine. Never dispatch the generated token or tools."""
        if self.endpoint != self._local_endpoint or self._streams:
            return
        self._prefill = asyncio.current_task()
        try:
            async for _ in self.stream(messages, tools, Completion(), max_tokens=1):
                pass
        except LlmError:
            # A cache miss is harmless. Avoid logging prompt or provider data here.
            log.debug("Préchargement de l’historique indisponible.")
        finally:
            self._prefill = None

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        result: Completion,
        *,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield text deltas; tool calls and the full text are collected into ``result``."""
        tools = model_tools(tools)
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": self.config.enable_thinking},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        url = self.endpoint
        # All sessions share a single llama-server slot. Any foreground request wins.
        warming = self._prefill is asyncio.current_task()
        if not warming:
            if self._prefill is not None:
                self._prefill.cancel()
            _dump(body)
        calls: dict[int, ToolCall] = {}
        reasoned = 0
        finished = False
        finish_reason = None
        self._streams += 1
        try:
            async with self.http.post(
                url,
                json=body,
                timeout=aiohttp.ClientTimeout(total=120, sock_read=60),
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    detail = (await response.text())[:300]
                    raise LlmError(f"LLM HTTP {response.status}: {detail}")
                async for raw in response.content:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        finished = True
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError as exc:
                        raise LlmError("LLM returned invalid streaming JSON") from exc
                    if not isinstance(chunk, dict):
                        raise LlmError("LLM returned an invalid streaming event")
                    if error := chunk.get("error"):
                        detail = error.get("message", "") if isinstance(error, dict) else error
                        raise LlmError(
                            f"LLM reported an error during generation: {str(detail)[:300]}")
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    for item in delta.get("tool_calls") or []:
                        index = item.get("index", 0)
                        call = calls.setdefault(
                            index, ToolCall(id=item.get("id") or f"call_{index}", name="")
                        )
                        function = item.get("function") or {}
                        call.name += function.get("name") or ""
                        call.arguments += function.get("arguments") or ""
                        if item.get("id"):
                            call.id = item["id"]
                    reasoned += len(delta.get("reasoning") or delta.get("reasoning_content") or "")
                    text = delta.get("content")
                    if text:
                        result.text += text
                        yield text
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise LlmError(f"LLM unreachable at {url}: {exc}") from exc
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LlmError("LLM returned malformed streaming content") from exc
        finally:
            self._streams -= 1
        if not finished and finish_reason is None:
            raise LlmError("LLM stream ended before completing the response")
        result.truncated = finish_reason not in {None, "tool_calls", "stop"}
        thinking_only = bool(reasoned and not result.text.strip() and not calls)
        if body["max_tokens"] != 1 and thinking_only:
            log.warning("Realtime1 n’a fourni aucun texte. Vérifiez la longueur des réponses.")
        if calls:
            # A truncated argument can still be valid JSON (or empty). Never execute
            # a partially generated action after a context/output limit was reached.
            if finish_reason not in {"tool_calls", "stop"}:
                raise LlmError("LLM did not complete its tool calls")
            for call in calls.values():
                try:
                    arguments = json.loads(call.arguments or "{}")
                except json.JSONDecodeError as exc:
                    raise LlmError("LLM returned incomplete tool arguments") from exc
                if not call.name or not isinstance(arguments, dict):
                    raise LlmError("LLM returned an invalid tool call")
        result.tool_calls = [c for _, c in sorted(calls.items()) if c.name]
