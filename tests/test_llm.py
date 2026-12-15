import json

import pytest

from localive.config import LlmConfig
from localive.llm import ChatClient, Completion, LlmError


class Response:
    status = 200

    def __init__(self, events):
        self.events = events
        self.content = self.lines()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def lines(self):
        for event in self.events:
            payload = event if isinstance(event, str) else json.dumps(event)
            yield f"data: {payload}\n".encode()


class Http:
    def __init__(self, events):
        self.events = events

    def post(self, *_args, **_kwargs):
        return Response(self.events)


def delta(content=None, calls=None, finish=None):
    return {"choices": [{"delta": {"content": content, "tool_calls": calls},
                         "finish_reason": finish}]}


def call(arguments, name="lights__set", index=0):
    return {"index": index, "id": "call_1", "function": {"name": name, "arguments": arguments}}


async def collect(events):
    result = Completion()
    client = ChatClient(Http(events), LlmConfig())
    text = "".join([piece async for piece in client.stream([], None, result)])
    return text, result


async def test_stream_collects_text_and_fragmented_tool_arguments():
    text, result = await collect([
        delta("Je regarde."), delta(calls=[call('{"room":')]),
        delta(calls=[call('"salon","on":true}', name="")]),
        delta(finish="tool_calls"), {"choices": [], "usage": {}}, "[DONE]",
    ])
    assert text == result.text == "Je regarde."
    assert result.tool_calls[0].name == "lights__set"
    assert json.loads(result.tool_calls[0].arguments) == {"room": "salon", "on": True}


@pytest.mark.parametrize("events", [
    [delta("Bonjour")],
    [delta("Bonjour"), {"error": {"message": "out of memory"}}, "[DONE]"],
    ["{broken", "[DONE]"],
    [None, "[DONE]"],
    [{"choices": [None]}, "[DONE]"],
])
async def test_stream_errors_are_not_reported_as_completed_answers(events):
    with pytest.raises(LlmError):
        await collect(events)


@pytest.mark.parametrize("arguments,finish", [
    ('{"room":', "tool_calls"), ("[]", "tool_calls"),
    ('{"on":true}', "length"), ("{}", None),
])
async def test_incomplete_actions_are_never_exposed_for_execution(arguments, finish):
    with pytest.raises(LlmError):
        await collect([delta(calls=[call(arguments)]), delta(finish=finish), "[DONE]"])


async def test_finish_reason_without_done_sentinel_is_supported():
    text, _ = await collect([delta("Bonjour"), delta(finish="stop")])
    assert text == "Bonjour"


class Recording(Http):
    def post(self, *_args, **kwargs):
        self.body = kwargs["json"]
        return Response(self.events)

async def test_requests_only_target_the_local_realtime_server():
    class Local(Recording):
        def post(self, url, **kwargs):
            assert url == "http://127.0.0.1:18081/v1/chat/completions"
            assert not kwargs.get("headers")
            return super().post(url, **kwargs)

    http = Local([delta("Oui.", finish="stop"), "[DONE]"])
    client = ChatClient(http, LlmConfig(), port=18081)
    output = [text async for text in client.stream([], None, Completion())]
    assert output == ["Oui."]
    assert http.body["model"] == "realtime1"
    assert "reasoning_effort" not in http.body
    assert http.body["chat_template_kwargs"]["enable_thinking"] is False


async def test_optional_reasoning_stays_out_of_voice_and_history():
    thinking = {"choices": [{"delta": {"reasoning_content": "Internal"}}]}
    http = Recording([thinking, delta("Oui.", finish="stop"), "[DONE]"])
    client = ChatClient(http, LlmConfig(enable_thinking=True))
    completion = Completion()
    spoken = [part async for part in client.stream([], None, completion)]
    assert http.body["chat_template_kwargs"]["enable_thinking"] is True
    assert spoken == ["Oui."] and completion.text == "Oui."


async def test_a_reply_spent_thinking_is_reported(caplog):
    thinking = {"choices": [{"delta": {"content": "", "reasoning": "The user"},
                             "finish_reason": None}]}
    text, _ = await collect([thinking, delta(finish="length"), "[DONE]"])
    assert text == ""
    assert "aucun texte" in caplog.text
