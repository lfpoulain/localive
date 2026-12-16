"""Spoken answers supported by a public search. No live connection needed."""

import json

import pytest

from localive import search
from localive.llm import ToolCall
from localive.spoken_facts import biography_claim, checked_date, date_question, sources, spoken_text
from tests.test_live import Client

QUESTION = "Quelle est la date de mort de Michael Jackson ?"
SEARCH = ToolCall("", "web_search", '{"query":"date du décès de Michael Jackson"}')


def test_sources_exclude_query_and_ignore_formats_without_a_day():
    assert sources(json.dumps({"query": "24 février 2012", "results": []})) == ""
    assert checked_date("24 février 2012", "2012 02 24") == "Le 24 février 2012."
    assert checked_date("1er août 2021", "le 1 aout 2021") == "Le 1er août 2021."
    assert checked_date("25 juin 2009", "26 juin 2009") is None
    assert date_question(QUESTION) and date_question("Quand est-elle née ?")
    assert not date_question("À quel âge est-elle morte ?")
    assert not date_question("Quand est née ma fille ?")
    assert not date_question("Quand ne faut-il pas arroser ?")
    assert not biography_claim("Rendez-vous le 25 juin 2009.")
    assert spoken_text("C’est confirmé. La consigne dit de faire une carte.") == "C’est confirmé."


@pytest.mark.parametrize("web", [True, False])
async def test_a_guess_is_not_spoken_or_displayed_before_verification(monkeypatch, web):
    lookups = []

    async def lookup(http, config, query):
        lookups.append(query)
        return [search.Result("Notice", "https://example.org", "Décès le 25 juin 2009.")]

    monkeypatch.setattr(search, "searxng", lookup)
    c = Client(
        [
            "Il est mort le 13 août 2009.",
            [SEARCH],
            "Il est mort le 25 juin 2009 à Los Angeles. La consigne dit de faire une carte.",
        ],
        tts_seconds=0.02,
    )
    c.session.s.http = object()
    try:
        await c.session.start({"tools": [{"type": "web_search"}] if web else []})
        await c.session.on_user_text(QUESTION)
        await c.wait_turn()
        history = str(c.session.history[-1].messages)
        assert len(lookups) == int(web)
        assert "13 août" not in history and "consigne" not in history
        assert ("Le 25 juin 2009." if web else "Je ne peux pas vérifier cette date.") in history
        assert not any("treize" in x or "consigne" in x for x, _ in c.tts.texts)
        assert len(c.tts.texts) == 1 + int(web)
    finally:
        await c.session.close("test_end")
