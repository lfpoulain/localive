"""Keep a spoken date tied to a result, without computing dates or selecting people."""

from __future__ import annotations

import json
import re

from .text import normalize

_MONTHS = (
    "janvier",
    "fevrier",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "aout",
    "septembre",
    "octobre",
    "novembre",
    "decembre",
)
_DATE = re.compile(r"\b(\d{1,2})(?:er)?\s+(" + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.I)
_BIOGRAPHY = re.compile(
    r"\b(?:mort|morte|deces|decedee?|nee|(?:est|suis|es|serait) ne|naissance)\b"
)
_META = re.compile(
    r"\b(?:la consigne (?:dit|demande|indique)|mes consignes|affiche-je une carte|"
    r"dois-je (?:afficher une carte|appeler l.outil)|web_search|[a-z]+__\w+)\b|<think>",
    re.I,
)


def spoken_text(text: str) -> str:
    """Remove planning accidentally emitted in the spoken channel, from that sentence on."""
    marker = _META.search(text)
    if not marker:
        return text
    prefix = text[: marker.start()]
    return prefix[: max(prefix.rfind(c) for c in ".!?…\n") + 1].strip()


def date_question(text: str) -> bool:
    words = " ".join(normalize(text))
    return bool(
        _BIOGRAPHY.search(words)
        and re.search(r"\b(?:quand|date|quel jour)\b", words)
        and not re.search(
            r"\b(?:ou et quand|et ou|pourquoi|depuis|combien|age|ma|mes|mon|notre|nos)\b", words
        )
    )


def biography_claim(text: str) -> bool:
    words = " ".join(normalize(text))
    return bool(_BIOGRAPHY.search(words) and _DATE.search(words))


def sources(output: str) -> str:
    """Only snippets and titles, never the query, can support a date."""
    try:
        data = json.loads(output)
    except (ValueError, RecursionError):
        return ""
    items = data.get("results") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return ""
    return "\n".join(
        " ".join(normalize(str(item.get(field) or "")))
        for item in items
        if isinstance(item, dict)
        for field in ("title", "content")
    )


def checked_date(text: str, evidence: str) -> str | None:
    match = _DATE.search(" ".join(normalize(text)))
    if not match:
        return None
    day, month, year = match.groups()
    d, m = int(day), _MONTHS.index(month) + 1
    if re.search(rf"\b0?{d}(?:er)? {month} {year}\b", evidence) or re.search(
        rf"\b{year} 0?{m} 0?{d}\b|\b0?{d} 0?{m} {year}\b", evidence
    ):
        label = {"fevrier": "février", "aout": "août", "decembre": "décembre"}.get(month, month)
        return f"Le {d}{'er' if d == 1 else ''} {label} {year}."
    return None
