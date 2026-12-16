"""The admin page's API: status, explained settings, secrets, reset, restart, log."""

import asyncio
import logging
from unittest.mock import patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from localive import settings
from localive.config import DEFAULT_BRAIN, load_config
from localive.server import LOG_BUFFER, App
from localive.webrtc import WebRtcError, WebRtcSession


@pytest.fixture
def config(tmp_path):
    model = tmp_path / DEFAULT_BRAIN
    model.parent.mkdir(parents=True)
    model.touch()
    file = tmp_path / "localive.toml"
    file.write_text('[server]\napi_key = ""\n[huggingface]\ntoken = "hf_secret"\n',
                    encoding="utf-8")
    return load_config(file)


@pytest.fixture
async def client(config):
    instance = App(config)
    app = instance.build()
    app.on_startup.clear()  # no models, no Docker
    async with TestClient(TestServer(app)) as http:
        http.instance = instance
        yield http


def test_every_setting_is_explained_and_secrets_are_never_returned(config):
    groups = settings.schema(config)["groups"]
    assert [g["id"] for g in groups] == ["turn", "brain", "server"]
    assert all(g["intro"] and g["icon"] for g in groups)
    entries = [s for g in groups for s in g["settings"]]
    assert {s["key"] for s in entries} == settings.ADMIN_KEYS
    essential = [s for s in entries if not s["advanced"]]
    assert len(essential) == 10
    assert all(s["help"] or s["choices"] or s["type"] == "bool" for s in essential)
    token = next(s for s in entries if s["key"] == "huggingface.token")
    assert token["secret"] and token["value"] == "" and token["is_set"] is True
    assert "hf_secret" not in str(groups)


def test_reset_removes_the_key_from_the_file(config):
    settings.apply(config, {"turn.check_ms": 240})
    assert "check_ms" in config.file.read_text(encoding="utf-8")
    result = settings.reset(config, ["turn.check_ms"])
    assert config.turn.check_ms == 200 and result["applied"] == ["turn.check_ms"]
    assert "check_ms" not in config.file.read_text(encoding="utf-8")
    assert "hf_secret" in config.file.read_text(encoding="utf-8")  # other values are kept


def test_one_brain_and_old_comparison_sections_still_load(tmp_path):
    from localive.config import Config

    assert not hasattr(Config(), "alt_brain")
    file = tmp_path / "localive.toml"
    file.write_text('[alt_brain]\nenabled = true\n[voice]\nmale = "Jules"\n', encoding="utf-8")
    config = load_config(file)
    assert config.voice.male == "Jules" and config.llm.model == "realtime1"


async def test_restart_pending_follows_what_is_saved(client):
    saved = await (await client.put("/api/settings", json={"voice.threads": 6})).json()
    assert saved["restart_pending"] == ["voice.threads"]
    threads = next(s for g in saved["groups"] for s in g["settings"] if s["key"] == "voice.threads")
    assert threads["value"] == 6 and client.instance.config.voice.threads == 4
    back = await (await client.put("/api/settings", json={"voice.threads": 4})).json()
    assert back["restart_pending"] == []  # the running value again: nothing to restart
    await client.put("/api/settings", json={"voice.threads": 6})
    reset = await (await client.post("/api/settings/reset",
                                     json={"keys": ["voice.threads"]})).json()
    assert reset["restart_pending"] == []


async def test_status_tells_cornelius_where_to_connect(client):
    status = await (await client.get("/api/status")).json()
    assert status["connection"]["urls"] == ["http://127.0.0.1:8787/v1"]
    assert status["connection"]["lan"] is False and status["sessions"] == []
    client.instance.config.server.host = "0.0.0.0"
    status = await (await client.get("/api/status")).json()
    assert status["connection"]["lan"] is True
    assert status["connection"]["urls"][-1] == "http://127.0.0.1:8787/v1"


@pytest.mark.parametrize(("host", "authority", "lan"), [
    ("::1", "[::1]", False), ("fd00::10", "[fd00::10]", True),
    ("192.168.1.20", "192.168.1.20", True),
])
def test_explicit_listen_address_in_client_url(config, host, authority, lan):
    config.server.host = host
    connection = App(config).connection()
    assert connection["urls"] == [f"http://{authority}:8787/v1"]
    assert connection["lan"] is lan


async def test_log_is_incremental(client):
    LOG_BUFFER.lines.clear()
    logging.getLogger("localive.test").addHandler(LOG_BUFFER)
    logging.getLogger("localive.test").setLevel(logging.INFO)
    logging.getLogger("localive.test").info("première ligne")
    first = (await (await client.get("/api/logs")).json())["lines"]
    assert first and first[-1]["text"].endswith("première ligne")
    logging.getLogger("localive.test").warning("deuxième ligne")
    more = (await (await client.get(f"/api/logs?after={first[-1]['n']}")).json())["lines"]
    assert [line["level"] for line in more] == ["WARNING"]


async def test_remote_admin_reads_require_a_configured_token(client, monkeypatch):
    monkeypatch.setattr("localive.server.is_loopback", lambda _address: False)
    for endpoint in ("/api/logs", "/api/settings", "/api/status"):
        assert (await client.get(endpoint)).status == 403
    assert (await client.get("/health")).status == 200
    client.instance.config.server.api_key = "admin-test"
    assert (await client.get("/api/logs")).status == 401
    assert (await client.get("/api/logs", headers={"Authorization": "Bearer admin-test"})).status \
        == 200


async def test_restart_waits_for_conversations_to_end(client):
    class Busy:
        id = "sess_busy"

    client.instance.sessions.add(Busy())
    response = await client.post("/api/restart")
    assert response.status == 409
    assert not client.instance.restart_requested
    client.instance.sessions.clear()


async def test_restart_marks_the_old_server_until_the_launcher_replaces_it(client):
    instance = client.instance
    instance.ready.set()
    health = await (await client.get("/health")).json()
    assert health["ready"] and not health["restarting"]
    # Keep the test server alive while checking what the browser sees during shutdown.
    with patch.object(asyncio.get_running_loop(), "call_later") as schedule:
        await instance.restart(None)
        await instance.restart(None)
        schedule.assert_called_once()
    health = await (await client.get("/health")).json()
    assert health["restarting"] and not health["ready"]
    async with client.ws_connect("/live") as ws:
        event = await ws.receive_json()
        assert event["error"] == {"code": "engine_not_ready", "message": "Localive redémarre."}
    response = await client.post("/v1/live/sessions", json={
        "session": {}, "transport": {"type": "webrtc", "sdp": "offer"}})
    assert response.status == 503 and not instance.sessions


async def test_restart_waits_during_webrtc_negotiation(client, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def negotiate(*_args):
        entered.set()
        await release.wait()
        raise WebRtcError("Offre invalide")

    monkeypatch.setattr(WebRtcSession, "answer", negotiate)
    client.instance.ready.set()
    offer = asyncio.ensure_future(client.post("/v1/live/sessions", json={
        "session": {}, "transport": {"type": "webrtc", "sdp": "offer"}}))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert (await client.post("/api/restart")).status == 409
    finally:
        release.set()
        response = await offer
    assert response.status == 400
    with patch.object(asyncio.get_running_loop(), "call_later"):
        assert (await client.instance.restart(None)).status == 200


async def test_admin_page_versions_its_assets(client):
    page = await (await client.get("/")).text()
    assert "/static/admin.css?v=" in page and "{{version}}" not in page


async def test_missing_hugging_face_access_is_guided_not_a_traceback(client, monkeypatch):
    from localive import hf, server

    async def no_access(self):
        raise hf.GatedModelError("La voix demande un jeton", "token", "gradium/phonon-40m-fr")

    opened = []
    monkeypatch.setattr(server.webbrowser, "open", opened.append)
    instance = client.instance
    instance.open_browser = True
    monkeypatch.setattr(server.Synthesizer, "start", no_access)
    monkeypatch.setattr(server.Transcriber, "start", lambda self: _done())
    monkeypatch.setattr(server.Transcriber, "close", lambda self: None)
    monkeypatch.setattr(instance.brain, "start", lambda http: _done())
    await instance.boot()
    status = await (await client.get("/api/status")).json()
    assert status["error_kind"] == "hf_token" and not status["ready"]
    assert opened == ["http://127.0.0.1:8787"]  # the admin page shows the way out


async def _done():
    return None


async def test_token_check_endpoint(client, monkeypatch):
    from localive import hf

    async def fake(http, token, repo):
        return ("ok", "Jeton valide") if token == "hf_good" else ("token", "Jeton refusé")

    monkeypatch.setattr(hf, "check_access", fake)
    good = await (await client.post("/api/hf/check", json={"token": "hf_good"})).json()
    bad = await (await client.post("/api/hf/check", json={"token": "hf_bad"})).json()
    assert good["state"] == "ok" and bad["state"] == "token"
    assert good["page"] == "https://huggingface.co/gradium/phonon-40m-fr"
    assert (await client.post("/api/hf/check", json={})).status == 400


def test_home_network_addresses_come_before_vpn_and_virtual_switches(monkeypatch):
    from localive import server

    monkeypatch.setattr(server.socket, "getaddrinfo", lambda *a, **k: [
        (0, 0, 0, "", ("100.114.39.116", 0)), (0, 0, 0, "", ("172.21.80.1", 0)),
        (0, 0, 0, "", ("10.0.0.10", 0)), (0, 0, 0, "", ("127.0.0.1", 0))])

    class NoRoute:
        def __init__(self, *a):
            raise OSError

    monkeypatch.setattr(server.socket, "socket", NoRoute)
    assert server.lan_addresses() == ["10.0.0.10", "172.21.80.1", "100.114.39.116"]


@pytest.mark.parametrize("model_id", ["realtime1-fr-light", "realtime1-fr-light-k6"])
async def test_models_are_downloaded_from_the_admin_page(client, monkeypatch, model_id):
    from localive import install
    from localive.catalog import BY_ID
    from localive.engines import server_binary

    def fake_hub_file(repo, filename, folder, progress=None):
        progress(5, 10)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_bytes(b"gguf")
        progress(10, 10)
        return folder / filename

    monkeypatch.setattr(install, "hub_file", fake_hub_file)
    rows = (await (await client.get("/api/models")).json())["models"]
    config = client.instance.config
    binary = server_binary(config, config.brain.llama_dir)
    binary.parent.mkdir(parents=True)
    binary.touch()
    assert [m["id"] for m in rows] == list(BY_ID)
    light = next(m for m in rows if m["id"] == model_id)
    assert not light["installed"] and light["state"] == "idle"
    response = await client.post("/api/models/download", json={"id": model_id})
    assert response.status == 200
    for _ in range(50):
        rows = (await (await client.get("/api/models")).json())["models"]
        light = next(m for m in rows if m["id"] == model_id)
        if light["state"] == "done":
            break
        await asyncio.sleep(0.02)
    assert light["installed"] and light["state"] == "done"
    assert light["file"] == "llama.cpp b13331"
    choices = next(s for g in settings.schema(client.instance.config)["groups"]
                   for s in g["settings"] if s["key"] == "brain.model")["choices"]
    assert light["path"] in choices  # offered in the dropdown right away
    saved = await client.put("/api/settings", json={"brain.model": light["path"]})
    assert (await saved.json())["restart_pending"] == ["brain.model"]
    assert load_config(config.file).brain.realtime_profile == BY_ID[model_id]
    assert (await client.post("/api/models/download", json={"id": "nope"})).status == 400


async def test_admin_only_offers_local_realtime_profiles(client):
    for path in ("/api/models/files", "/api/brain/models"):
        assert (await client.post(path, json={})).status == 404
    response = await client.post("/api/models/download",
                                 json={"repo": "someone/X-GGUF", "file": "X-Q4_K_M.gguf"})
    assert response.status == 400
    for key, value in (("brain.backend", "ollama"), ("decision.enabled", True),
                       ("routing.enabled", True), ("brain.audio_input", "off")):
        assert (await client.put("/api/settings", json={key: value})).status == 400
        assert (await client.post("/api/settings/reset", json={"keys": [key]})).status == 400


async def test_admin_can_pause_an_active_session_and_reports_effective_microphone(client):
    from tests.test_live import Client

    c = Client()
    session = c.session
    session.config = client.instance.config
    client.instance.sessions.add(session)
    try:
        await session.start({"welcome_message": "Bonjour."})
        assert session.microphone == "open"
        assert (await client.put("/api/settings", json={"turn.wait_for_reply": True})).status == 200
        status = await (await client.get("/api/status")).json()
        assert status["wait_for_reply"] and status["sessions"][0]["microphone"] == "held"
        assert status["sessions"][0]["wait_for_reply"]
        assert status["sessions"][0]["transcription"] == "off"
        await c.wait_turn()
        assert session.microphone == "open"
    finally:
        client.instance.sessions.discard(session)
        await session.close("test")


async def test_health_and_new_sessions_notice_a_dead_local_engine(client):
    from unittest.mock import Mock

    app = client.instance
    app.ready.set()
    app.brain.process = Mock(returncode=17)
    app.brain.process.poll.return_value = 17
    health = await (await client.get("/health")).json()
    assert not health["ready"] and "17" in health["error"]
    assert await app._wait_ready() == health["error"]


async def test_restart_does_not_interrupt_a_model_download(client, monkeypatch):
    monkeypatch.setattr(client.instance.downloads, "busy", lambda: True)
    assert (await client.post("/api/restart")).status == 409
    assert not client.instance.restart_requested
