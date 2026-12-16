"""Installer helpers: verified, resumable downloads and llama.cpp archives."""

import argparse
import hashlib
import io
import tarfile
import tomllib
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from localive import install
from localive.config import load_config


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_download_checks_size_and_hash_and_resumes(tmp_path):
    data = b"llama" * 1000
    source = tmp_path / "source.bin"
    source.write_bytes(data)
    target = tmp_path / "out" / "model.bin"
    install.download(source.as_uri(), target, len(data), digest(data))
    assert target.read_bytes() == data
    install.download("file:///nowhere", target, len(data), digest(data))  # already verified
    target.unlink()
    with pytest.raises(install.InstallError, match="SHA-256"):
        install.download(source.as_uri(), target, len(data), digest(b"other"))
    assert not target.exists() and not target.with_name("model.bin.part").exists()


def test_short_download_keeps_partial_file_for_next_range_request(tmp_path, monkeypatch):
    data = b"official weights"
    ranges = []

    def fetch(request, timeout):
        ranges.append(request.get_header("Range"))
        response = io.BytesIO(data[:5] if len(ranges) == 1 else data[5:])
        response.status = 206
        return response

    monkeypatch.setattr(install.urllib.request, "urlopen", fetch)
    target = tmp_path / "router.gguf"
    with pytest.raises(install.InstallError, match="incomplet"):
        install.download("https://example.test/model", target, len(data), digest(data))
    assert not target.exists() and target.with_suffix(".gguf.part").read_bytes() == data[:5]
    install.download("https://example.test/model", target, len(data), digest(data))
    assert ranges == ["bytes=0-", "bytes=5-"]
    assert target.read_bytes() == data and not target.with_suffix(".gguf.part").exists()


def test_llama_server_is_found_in_zip_and_nested_tar(tmp_path):
    zipped = tmp_path / "a.zip"
    with zipfile.ZipFile(zipped, "w") as bundle:
        bundle.writestr("llama-server.exe", "x")
        bundle.writestr("ggml.dll", "x")
    nested = tmp_path / "b.tar.gz"
    payload = tmp_path / "build" / "bin"
    payload.mkdir(parents=True)
    (payload / "llama-server").write_text("x")
    (payload / "libggml.so").write_text("x")
    with tarfile.open(nested, "w:gz") as bundle:
        bundle.add(tmp_path / "build", arcname="build")
    for archive in (zipped, nested):
        out = tmp_path / f"x-{archive.stem}"
        if archive.suffix == ".zip":
            zipfile.ZipFile(archive).extractall(out)
        else:
            tarfile.open(archive).extractall(out, filter="data")
        found = [p.name for p in out.rglob("*") if p.name.startswith("llama-server")]
        assert found


def test_every_llama_asset_is_pinned():
    for (system, backend), (asset, size, sha) in install.LLAMA_AUDIO.items():
        assert install.AUDIO_LLAMA_TAG in asset and size > 1_000_000 and len(sha) == 64
        assert system in ("win32", "linux") and backend in ("vulkan", "cuda", "cpu")


def test_windows_cpu_install_and_auto_rerun_reuse_the_pinned_runtime(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(install.sys, "platform", "win32")
    config = load_config()
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("llama-server.exe", "test")
        bundle.writestr("ggml-cpu.dll", "test")
    asset = "llama-b13331-bin-win-cpu-x64.zip"
    fetched = []

    def fetch(url, path, size, digest):
        assert url.endswith("/b13331/" + asset) and path.name == asset
        assert size == 27_313_830
        assert digest == "0bd6766ed70482cdc66a5cf51353df63129fdf85d85e963289ad05fcf413ff2f"
        fetched.append(asset)
        return archive

    monkeypatch.setattr(install, "download", fetch)
    folder = install.install_llama(config, "cpu")
    assert folder == ".runtime/llama/b13331-cpu"
    assert (config.path(folder) / "ggml-cpu.dll").is_file()
    config.file.write_text(install.to_toml({"brain": {"llama_dir": folder}}), encoding="utf-8")
    assert install.install_llama(load_config(), "auto") == folder
    assert fetched == [asset]


def test_first_config_is_written_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    written = install.first_config(config, "cuda", ".runtime/llama/b13331-cuda")
    values = tomllib.loads((tmp_path / "localive.toml").read_text(encoding="utf-8"))
    assert values["asr"]["device"] == "cuda"
    assert values["brain"]["llama_dir"] == ".runtime/llama/b13331-cuda"
    assert written.brain.llama_dir == ".runtime/llama/b13331-cuda"
    (tmp_path / "localive.toml").write_text("[voice]\nfemale = \"Hélène\"\n", encoding="utf-8")
    kept = install.first_config(load_config(), "cpu", ".runtime/llama/b13331-vulkan")
    assert kept.voice.female == "Hélène"  # an existing file is never overwritten


def test_powershell_scripts_keep_their_bom():
    """Windows PowerShell 5 reads a .ps1 without BOM as ANSI: every accent breaks."""
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for script in scripts.glob("*.ps1"):
        assert script.read_bytes().startswith(b"\xef\xbb\xbf"), script.name


def test_extra_brains_are_chosen_by_name():
    assert install.extra_brains("Realtime1-FR-Light") == ["realtime1-fr-light"]
    assert install.extra_brains("all") == list(install.BY_ID)
    with pytest.raises(argparse.ArgumentTypeError):
        install.extra_brains("llama-70b")
    doc = Path("docs/installation.md").read_text(encoding="utf-8")
    assert all(f"`{name}`" in doc for name in install.BY_ID)


@pytest.mark.parametrize("names", [[], ["realtime1-fr-light"], ["realtime1-fr-light-k6"], ["all"]])
def test_install_realtime_with_one_shared_encoder(tmp_path, monkeypatch, names):
    monkeypatch.chdir(tmp_path)
    args = ["localive.install", "--device", "cuda"]
    monkeypatch.setattr(install.sys, "argv", args + (["--models", *names] if names else []))
    monkeypatch.setattr(install, "install_llama", lambda *_: ".runtime/llama/b13331-vulkan")
    monkeypatch.setattr(install, "prepare_speech", AsyncMock())
    monkeypatch.setattr(install, "check_docker", lambda: "ok")
    files = []
    monkeypatch.setattr(install, "hub_file", lambda repo, name, folder: files.append(name))
    install.main()
    profiles = install.extra_brains(names[0]) if names else ["realtime1-fr"]
    model = install.BY_ID[profiles[0]]
    config = load_config()
    assert config.brain.model == model.path and config.turn.wait_for_reply
    assert files.count(model.extras[0]) == 1
    assert set(files) == {*(install.BY_ID[p].file for p in profiles),
                          model.extras[0], install.SMART_TURN[1]}
    assert "decision" not in config.file_values and "routing" not in config.file_values
