from unittest.mock import AsyncMock, Mock

import pytest

from localive.catalog import CATALOG
from localive.config import Config
from localive.engines import Brain, EngineError, installed, server_binary


@pytest.fixture(params=CATALOG, ids=lambda model: model.id)
def config(tmp_path, request):
    config = Config(root=tmp_path)
    config.brain.model = request.param.path
    binary = server_binary(config, config.brain.llama_dir)
    binary.parent.mkdir(parents=True)
    binary.touch()
    for path in request.param.paths:
        config.path(path).parent.mkdir(parents=True, exist_ok=True)
        config.path(path).touch()
    return config.finalize()


def test_single_local_engine_uses_the_matching_weights_and_encoder(config):
    profile = config.brain.realtime_profile
    assert installed(config, profile)
    command = Brain(config).command()
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("-m") + 1] == str(config.path(profile.path))
    assert command[command.index("--mmproj") + 1] == str(config.path(profile.paths[1]))
    assert command[command.index("--parallel") + 1] == "1"
    assert command[command.index("-fa") + 1] == "on"
    assert command[command.index("-ctk") + 1] == command[command.index("-ctv") + 1] == "q8_0"


@pytest.mark.parametrize("missing", ["model", "encoder", "runtime"])
async def test_incomplete_profiles_cannot_run_in_text_mode(config, missing):
    profile = config.brain.realtime_profile
    path = {"model": config.path(profile.path), "encoder": config.path(profile.paths[1]),
            "runtime": server_binary(config, config.brain.llama_dir)}[missing]
    path.unlink()
    assert not installed(config, profile)
    brain = Brain(config)
    with pytest.raises(EngineError, match="Encodeur"):
        await brain.start(None)
    assert brain.process is None


async def test_never_reuse_an_unknown_running_server(config):
    brain = Brain(config)
    brain.healthy = AsyncMock(return_value=True)
    brain._spawn = Mock()
    with pytest.raises(EngineError, match="occupé"):
        await brain.start(None)
    brain._spawn.assert_not_called()


async def test_start_requires_audio_probe_and_releases_a_failed_process(config):
    brain = Brain(config)
    brain.healthy = AsyncMock(side_effect=[False, True])
    brain._spawn = Mock()
    brain.process = Mock()
    brain.process.poll.return_value = None
    brain.stop = Mock()
    brain._probe_audio = AsyncMock(side_effect=EngineError("audio indisponible"))
    with pytest.raises(EngineError, match="audio indisponible"):
        await brain.start(None)
    brain._probe_audio.assert_awaited_once()
    brain.stop.assert_called_once()
