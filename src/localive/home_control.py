"""Cross-check a proposed switch operation. A transcript can veto, never create a call."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .text import normalize

if TYPE_CHECKING:
    from .llm import ToolCall

CONTROL = "home_assistant__control"
INCOMPLETE = "Je n’ai rien changé. Quels appareils veux-tu commander ?"
_DIRECTION = re.compile(
    r"\b(?P<off>etein(?:s|t|dre)|eteign(?:ez|ons)|coupe[rz]?|desactive[rz]?)\b"
    r"|\b(?P<on>allum(?:e|es|er|ez|ons)|active[rz]?)\b"
)
_NUMBERS = ("zero", "une", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix")
_COUNT = re.compile(
    r"\b(?:les |mes |ces )?(" + "|".join(_NUMBERS[2:]) + r"|[2-9]|10) "
    r"(?:lampes?|lumieres?|ampoules?|prises?|interrupteurs?|appareils?|spots?)\b"
)
_NEGATION = re.compile(
    r"\b(?:ne|n) (?:\w+ ){0,2}(?:allum|etei|coup|activ|desactiv)\w* (?:pas|plus|jamais)\b"
)


@dataclass(frozen=True)
class Intent:
    direction: str = ""
    count: int | None = None
    blocked: bool = False


def intent(text: str) -> Intent:
    phrase = " ".join(normalize(text))
    actions = {"turn_" + str(m.lastgroup) for m in _DIRECTION.finditer(phrase)}
    negated = bool(
        _NEGATION.search(phrase)
        or re.search(
            r"\b(?:allume|eteins|coupe|active|desactive) (?:pas|plus|jamais)\b"
            r"|\b(?:pas|jamais) (?:l |les )?(?:allumer|eteindre|couper|activer|desactiver)\b",
            phrase,
        )
    )
    count = None
    if len(matches := _COUNT.findall(phrase)) == 1:
        word = matches[0]
        count = int(word) if word.isdigit() else _NUMBERS.index(word)
    state_question = bool(
        re.search(
            r"\b(?:est|sont|reste|restent) (?:elles? |ils? |bien |encore )*(?:allume|eteint)e?s?\b",
            phrase,
        )
    ) and not re.search(r"\b(?:si|peux|pourrais|voudrais|veux|faut|doit)\b", phrase)
    direction = next(iter(actions)) if len(actions) == 1 else ""
    return Intent(direction, count, negated or state_question)


def switches(calls: list[ToolCall]) -> list[tuple[ToolCall, dict]]:
    found = []
    for call in calls:
        if call.name != CONTROL:
            continue
        try:
            args = json.loads(call.arguments or "{}")
        except (ValueError, RecursionError):
            continue  # invalid parameters are rejected by Cornelius
        if isinstance(args, dict) and args.get("action") in ("turn_on", "turn_off"):
            found.append((call, args))
    return found


def targets(args: dict) -> list[str]:
    extra = args.get("additionalEntityIds")
    ids = [args.get("entityId"), *(extra if isinstance(extra, list) else [])]
    return [value for value in ids if isinstance(value, str) and value]


def check(request: Intent, operations: list[tuple[ToolCall, dict]]) -> str:
    if request.blocked:
        return "Je n’ai pas pu vérifier l’ordre. Aucune commande envoyée."
    if request.direction and any(args["action"] != request.direction for _, args in operations):
        return "Je n’ai rien changé. Tu veux allumer ou éteindre ?"
    ids = [name for _, args in operations for name in targets(args)]
    if not ids or len(ids) != len(set(ids)):
        return "Je n’ai rien changé. Peux-tu préciser la cible ?"
    if request.count and len(ids) != request.count:
        return INCOMPLETE
    return ""


def _result(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) and not data.get("error") else {}


def confirmation(operations: list[tuple[ToolCall, dict]], outputs: dict[str, str]) -> str:
    """Only acknowledge the exact lights/switches confirmed by Cornelius."""
    checked = 0
    size = 0
    actions = set()
    for call, args in operations:
        ids = targets(args)
        if not ids or not all(i.startswith(("light.", "switch.")) for i in ids):
            return ""
        size += len(ids)
        actions.add(args["action"])
        envelope = _result(outputs.get(call.id, ""))
        result = envelope.get("result")
        if not isinstance(result, dict):
            continue
        if len(ids) > 1:
            devices = result.get("devices")
            if isinstance(devices, list):
                verified = {
                    d["entityId"]
                    for d in devices
                    if isinstance(d, dict)
                    and isinstance(d.get("entityId"), str)
                    and d.get("confirmed") is True
                    and d.get("accepted") is True
                    and d.get("status") == "succeeded"
                }
                count = len(set(ids) & verified)
                if count < len(ids) or (
                    envelope.get("status") == "succeeded"
                    and result.get("confirmed") is True
                    and result.get("accepted") is True
                ):
                    checked += count
        elif (
            envelope.get("status") == "succeeded"
            and result.get("accepted") is True
            and result.get("confirmed") is True
        ):
            entity = result.get("entity")
            expected = "on" if args["action"] == "turn_on" else "off"
            if (
                isinstance(entity, dict)
                and entity.get("id") == ids[0]
                and entity.get("state") == expected
            ):
                checked += 1
    if not checked:
        return "Je n’ai pas pu confirmer le changement."
    if checked < size:
        return f"État confirmé pour {checked} sur {size}. Le reste est incertain."
    if len(actions) > 1:
        return f"Les {size} changements sont confirmés."
    state = "allumé" if "turn_on" in actions else "éteint"
    return f"C’est {state}." if size == 1 else f"Les {size} appareils sont {state}s."
