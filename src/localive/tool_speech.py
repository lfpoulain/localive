"""Speech streaming, tool acknowledgements and verified answers."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from . import home_control, spoken_facts
from .text import clean_for_speech, normalize

if TYPE_CHECKING:
    from .llm import Completion

FINAL_SUMMARY = "speak_summary"
TOOL_WAIT_NOTICE = "J’attends le résultat."


def allows_summary_choice(tool: dict) -> bool:
    schema = tool.get("function", {}).get("parameters", {})
    props = schema.get("properties")
    # Only extend closed, plain object schemas. Open schemas may use arbitrary business keys.
    return (schema.get("type") == "object" and schema.get("additionalProperties") is False
            and isinstance(props, dict) and FINAL_SUMMARY not in props
            and not schema.keys() & {"allOf", "anyOf", "oneOf", "$ref", "patternProperties",
                                     "if", "not", "maxProperties", "propertyNames"})


def model_tools(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return tools
    out = []
    for tool in tools:
        if allows_summary_choice(tool):
            function = tool["function"]
            schema = function["parameters"]
            props = {**schema["properties"], FINAL_SUMMARY: {
                "type": "boolean", "description": "Réponse vocale Localive"}}
            tool = {**tool, "function": {**function, "parameters": {**schema, "properties": props}}}
        out.append(tool)
    return out


def extract_summary_choice(arguments: str) -> tuple[str, bool]:
    values = json.loads(arguments or "{}")
    if not isinstance(values, dict) or FINAL_SUMMARY not in values:
        return arguments, False
    use_summary = values.pop(FINAL_SUMMARY) is True
    return json.dumps(values, ensure_ascii=False), use_summary


def card_acknowledged(raw: str) -> bool:
    """A display receipt is not a request for a second spoken answer."""
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return False
    return isinstance(data, dict) and data.get("accepted") is True and not data.get("error")


def spoken_tool_result(output: object) -> str:
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except (ValueError, RecursionError):
            return ""
    if (not isinstance(output, dict) or type(output.get("schemaVersion")) is not int
            or output["schemaVersion"] != 1 or output.get("status") != "succeeded"
            or output.get("error") is not None):
        return ""
    result = output.get("result")
    if result is not None and not isinstance(result, dict):
        return ""
    if isinstance(result, dict):
        if any(key in result and not isinstance(result[key], bool)
               for key in ("accepted", "confirmed")):
            return ""
        if result.get("stale") or result.get("error") or result.get("accepted") is False:
            return ""
        if result.get("accepted") is True and result.get("confirmed") is not True:
            return "La demande a été transmise."
        if "confirmed" in result and result["confirmed"] is not True:
            return ""
    summary = output.get("summary")
    if isinstance(summary, str) and 0 < len(summary) <= 300:
        cleaned = clean_for_speech(summary)
        if any(c.isalnum() for c in cleaned):
            return cleaned
    return ""


_DATE_DIFFERENCE = "date__difference"
# A long chunk can end between the number and its unit. Only the last word of a
# compound number is needed ("six mille cent trente-six", "quatre-vingts").
_DURATION = re.compile(
    r"\b(?:\d+|une?|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|treize|"
    r"quatorze|quinze|seize|vingts?|trente|quarante|cinquante|soixante|cents?|mille|millions?)"
    r"(?:\s*(?:jours?|semaines?|mois|ans?|années?)\b|$)",
    re.I,
)


class RoundSpeech:
    """Defer possible device acknowledgements and estimates for legacy date tools.

    Tool calls arrive after the text stream. A guess preceding a date calculation
    must reach neither the voice nor the next model round as a stated fact.
    """

    def __init__(self, say: Callable[[str], None], tools: set[str], seen: set[str]) -> None:
        self.say = say
        self.tools = tools
        self.seen = seen
        self.filtered = False
        self.internal = False
        self.spoken: list[str] = []
        self.pending: list[str] = []

    def push(self, sentence: str, *, wait_for_sources: bool = False) -> None:
        if self.internal:
            return
        public = spoken_facts.spoken_text(sentence)
        if public != sentence:
            self.filtered = self.internal = True
            if not public:
                return
            sentence = public
        possible_action = home_control.CONTROL in self.tools and re.search(
            r"\b(?:allum\w*|etei\w*|coupe\w*|activ\w*|desactiv\w*|fait|ok|oui|commande|"
            r"regle\w*|confirme\w*|d accord|lumiere\w*|lampe\w*|prise\w*|appareil\w*)\b",
            " ".join(normalize(sentence)),
        )
        estimate = _DATE_DIFFERENCE in self.tools and _DURATION.search(clean_for_speech(sentence))
        if (wait_for_sources or self.pending or estimate or possible_action
                or spoken_facts.biography_claim(sentence)):
            self.pending.append(sentence)
        else:
            self._emit(sentence)

    def _emit(self, sentence: str) -> None:
        # Keep punctuation inside numbers, signs and units. Never deduplicate across user turns.
        keep = []
        for part in re.split(r"(?<=[.!?…])\s+", sentence.strip()):
            key = clean_for_speech(part).casefold().rstrip(".!…")
            if key and key in self.seen:
                self.filtered = True
                continue
            self.seen.add(key)
            keep.append(part)
        if keep:
            text = " ".join(keep)
            self.spoken.append(text)
            self.say(text)

    def review_date(
        self, completion: Completion, *, date_only: bool, evidence: str, may_search: bool
    ) -> bool:
        """Return True to ask the model for sources once, never dispatch a guess."""
        if self.spoken or not (date_only or spoken_facts.biography_claim(completion.text)):
            return False
        names = {call.name for call in completion.tool_calls}
        if not names <= {"web_search", "ui__show_luna_card"}:
            return False
        self.pending.clear()
        if "web_search" in names:
            completion.text = ""
            completion.tool_calls = [
                c for c in completion.tool_calls if c.name == "web_search"
            ]
        elif may_search and "web_search" in self.tools:
            return True
        else:
            date = spoken_facts.checked_date(completion.text, evidence)
            if date:
                answer = date if date_only else spoken_facts.spoken_text(completion.text)
            else:
                answer = "Je ne peux pas vérifier cette date."
                completion.tool_calls = []
            completion.text = answer
            self.filtered = False
            self._emit(answer)
        return False

    def finish(self, completion: Completion) -> None:
        if self.pending and (home_control.switches(completion.tool_calls)
                             or any(c.name == _DATE_DIFFERENCE for c in completion.tool_calls)):
            self.filtered = True
        else:
            for sentence in self.pending:
                self._emit(sentence)
        if self.filtered:
            completion.text = " ".join(self.spoken)
