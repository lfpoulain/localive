import tomllib

import pytest

from localive import settings
from localive.config import DEFAULT_BRAIN, load_config


@pytest.fixture
def config(tmp_path):
    model = tmp_path / DEFAULT_BRAIN
    model.parent.mkdir(parents=True)
    model.touch()
    file = tmp_path / "localive.toml"
    file.write_text("[server]\nport = 9999\n", encoding="utf-8")
    return load_config(file)


def test_schema_lists_values_and_defaults(config):
    entries = {s["key"]: s for g in settings.schema(config)["groups"] for s in g["settings"]}
    assert entries["server.port"]["value"] == 9999 and entries["server.port"]["default"] == 8787
    assert entries["voice.female"]["restart"]
    assert entries["voice.default"]["choices"] == ["female", "male"]
    assert entries["llm.temperature"]["type"] == "float"


def test_device_vocabulary_is_opt_in_and_persisted(config):
    assert config.asr.device_vocabulary is False
    assert settings.apply(config, {"asr.device_vocabulary": True}) == {
        "applied": ["asr.device_vocabulary"], "restart_required": []}
    assert config.asr.device_vocabulary and load_config(config.file).asr.device_vocabulary
    settings.reset(config, ["asr.device_vocabulary"])
    assert not config.asr.device_vocabulary and not load_config(config.file).asr.device_vocabulary


def test_live_values_apply_and_everything_is_saved(config):
    result = settings.apply(
        config, {"llm.temperature": 1, "turn.check_ms": 300, "brain.context": 32768}
    )
    assert config.llm.temperature == 1.0 and config.turn.check_ms == 300
    assert config.brain.context == 24576  # restart-only: unchanged in memory
    assert result == {
        "applied": ["llm.temperature", "turn.check_ms"],
        "restart_required": ["brain.context"],
    }
    saved = tomllib.loads(config.file.read_text(encoding="utf-8"))
    assert saved["server"]["port"] == 9999  # untouched settings are kept
    assert saved["llm"]["temperature"] == 1.0
    assert saved["brain"]["context"] == 32768
    assert load_config(config.file).brain.context == 32768


@pytest.mark.parametrize(
    "changes",
    [{"llm.nope": 1}, {"voice.default": "robot"}, {"turn.check_ms": 10}, {"llm.tools": "yes"}],
)
def test_invalid_changes_touch_nothing(config, changes):
    before = config.file.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        settings.apply(config, changes)
    assert config.file.read_text(encoding="utf-8") == before


def test_invalid_saved_values_block_commit_and_leave_disk_untouched(config):
    config.file_values.setdefault("brain", {})["port"] = 0
    before = config.file.read_bytes()
    with pytest.raises(ValueError, match="port"):
        settings.apply(config, {"llm.temperature": 1})
    assert config.file.read_bytes() == before


@pytest.mark.parametrize("action", ["apply", "reset"])
def test_failed_save_keeps_disk_and_running_state(config, monkeypatch, action):
    settings.apply(config, {"llm.temperature": 0.75})
    before = config.file.read_bytes()

    def fail(_source, _destination):
        raise OSError("disk unavailable")

    monkeypatch.setattr(settings.os, "replace", fail)
    with pytest.raises(OSError, match="disk unavailable"):
        if action == "apply":
            settings.apply(config, {"llm.temperature": 1.0})
        else:
            settings.reset(config, ["llm.temperature"])
    assert config.file.read_bytes() == before and config.llm.temperature == 0.75
    assert config.file_values["llm"]["temperature"] == 0.75
    assert not list(config.file.parent.glob("*.tmp"))


def test_toml_strings_are_escaped(config):
    settings.apply(config, {"voice.female": 'voix "maison" \\ é.safetensors'})
    assert load_config(config.file).voice.female == 'voix "maison" \\ é.safetensors'


def test_only_complete_installed_realtime_profiles_can_be_selected(config):
    from localive.catalog import REALTIME1, REALTIME1_LIGHT
    from localive.engines import server_binary

    model = settings.BY_KEY["brain.model"]
    for name in ("models/Qwen3-4B/a.gguf", "models/Gemma/b.gguf", REALTIME1_LIGHT.path):
        path = config.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert settings.choices_for(model, config)[0] == []  # missing encoder and runtime
    config.path(REALTIME1.paths[1]).touch()
    assert settings.choices_for(model, config)[0] == []
    binary = server_binary(config, config.brain.llama_dir)
    binary.parent.mkdir(parents=True)
    binary.touch()
    assert settings.choices_for(model, config)[0] == [REALTIME1.path, REALTIME1_LIGHT.path]
    result = settings.apply(config, {"brain.model": REALTIME1_LIGHT.path})
    assert result["restart_required"] == ["brain.model"]
    for invalid in ("models/Gemma/b.gguf", "models/absent.gguf"):
        with pytest.raises(ValueError):
            settings.apply(config, {"brain.model": invalid})


def test_retired_providers_and_secrets_are_removed_on_next_save(config):
    config.file.write_text(
        '[brain]\nbackend = "ollama"\nmanaged = false\naudio_input = "off"\n'
        '[llm]\nurl = "https://example.invalid"\napi_key = "private"\n'
        '[decision]\nenabled = true\n[routing]\nenabled = true\n',
        encoding="utf-8",
    )
    before = config.file.read_bytes()
    current = load_config(config.file).finalize()
    assert before == config.file.read_bytes()
    assert current.brain.model == DEFAULT_BRAIN
    settings.apply(current, {"turn.wait_for_reply": True})
    assert tomllib.loads(config.file.read_text(encoding="utf-8")) == {
        "turn": {"wait_for_reply": True}}


def test_settings_reference_in_docs_is_up_to_date():
    from pathlib import Path

    doc = Path(__file__).resolve().parents[1] / "docs" / "reglages.md"
    assert doc.read_text(encoding="utf-8") == settings.reference_markdown(), (
        "docs/reglages.md est périmé : python -m localive.settings > docs/reglages.md")
