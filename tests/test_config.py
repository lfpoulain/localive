import pytest

from localive.config import Config, load_config


def test_defaults_without_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config.server.port == 8787
    assert config.asr.model == "moondream/parakeet-ultra"
    assert config.voice.model == "hf://gradium/phonon-40m-fr"
    assert config.llm.model == "realtime1"
    assert config.brain.model.endswith("Realtime1-Mini-Thinker-FR-E192-IQ2_S.gguf")
    assert config.llm.temperature == .6 and config.llm.max_tokens == 600
    assert not hasattr(config, "decision") and not hasattr(config, "routing")


def test_toml_overrides(tmp_path):
    file = tmp_path / "localive.toml"
    file.write_text(
        '[server]\napi_key = "secret"\n[vad]\nsilence_ms = 800\n[llm]\ntool_timeout_s = 30\n'
        '[brain]\nport = 9000\nextra_args = "--threads 4"\n[voice]\nfemale = "Tiphaine"\n'
        '[decision]\nmodel = "models/arbiter.gguf"\nllama_dir = "runtime/arbiter"\n'
        '[alt_brain]\nllama_dir = ".runtime/llama/cuda"\n[alt_brain_2]\nenabled = true\n'
        '[expert]\nenabled = true\nbackend = "localive"\nlocal_model = "missing.gguf"\n',
        encoding="utf-8",
    )
    config = load_config(file)
    assert config.server.api_key == "secret"
    assert config.vad.silence_ms == 800
    assert config.llm.tool_timeout_s == 30.0
    assert config.brain.port == 9000
    assert not hasattr(config.brain, "extra_args")
    assert "decision" not in config.file_values
    assert config.voice.female == "Tiphaine"
    assert "alt_brain" not in config.file_values  # removed sections: ignored, then dropped
    assert "expert" not in config.file_values and not hasattr(config, "expert")
    assert config.root == tmp_path


@pytest.mark.parametrize(
    "content", ["[server]\nprot = 1\n", '[server]\nport = "80"\n', "server = 3\n", "[tts]\nx = 1\n"]
)
def test_invalid_settings_are_rejected(tmp_path, content):
    file = tmp_path / "localive.toml"
    file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(file)


def test_legacy_config_maps_to_local_realtime_without_external_endpoint(tmp_path):
    file = tmp_path / "localive.toml"
    file.write_text(
        '[brain]\nmodel = "models/old.gguf"\nllama_dir = ".runtime/llama/b11960-cpu"\n'
        'extra_args = "-m other.gguf"\n[llm]\nurl = "https://example.invalid/v1"\n'
        '[decision]\nassistant_name = "Iris"\nenabled = true\n[turn]\nwait_for_reply = true\n'
        'goodbye_mode = "d3"\n[routing]\nenabled = true\n',
        encoding="utf-8",
    )
    cfg = load_config(file).finalize()
    assert cfg.brain.realtime_profile.id == "realtime1-fr"
    assert cfg.brain.llama_dir == ".runtime/llama/b13331-cpu"
    assert cfg.turn.wait_for_reply and cfg.turn.assistant_name == "Iris"
    assert not {"routing", "decision"} & cfg.file_values.keys()
    assert not cfg.file_values["llm"]


def test_only_catalog_profiles_can_start():
    cfg = Config()
    cfg.brain.model = "models/custom.gguf"
    with pytest.raises(ValueError, match="Realtime1"):
        cfg.finalize()


@pytest.mark.parametrize(
    "requested, expected",
    [("cedar", "male"), ("marin", "female"), ("male", "male"), (None, "female"), ("", "female")],
)
def test_openai_voice_names_map_to_a_gender(requested, expected):
    assert Config().gender(requested) == expected


def test_toml_saved_with_a_bom_by_notepad_loads(tmp_path):
    file = tmp_path / "localive.toml"
    file.write_bytes("﻿[server]\nport = 9001\n".encode())
    assert load_config(file).server.port == 9001


def test_missing_chosen_brain_falls_back_to_the_installed_one(tmp_path):
    from localive.config import DEFAULT_BRAIN

    file = tmp_path / "localive.toml"
    file.write_text('[brain]\nmodel = "models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf"\n',
                    encoding="utf-8")
    (tmp_path / DEFAULT_BRAIN).parent.mkdir(parents=True)
    (tmp_path / DEFAULT_BRAIN).touch()
    config = load_config(file).finalize()
    assert config.brain.model == DEFAULT_BRAIN  # starts: the admin page can pick another
