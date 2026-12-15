"""Installer shared by scripts/setup.ps1 (Windows) and scripts/install-linux.sh (Linux).

    python -m localive.install [--device auto|cpu|cuda] [--llama auto|vulkan|cuda|cpu]
                               [--skip-voice]
                               [--models realtime1-fr-light|realtime1-mini-thinker|all]

Every download is checked against a published size and SHA-256 and resumes after an
interruption; what is already verified is kept, so running it again is safe.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import http.client
import json
import logging
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from .catalog import BY_ID, BY_PATH, DEFAULT_ID
from .config import AUDIO_LLAMA_TAG, Config, load_config
from .settings import to_toml

# llama.cpp builds with Realtime1 audio support, pinned by SHA-256.
LLAMA_AUDIO = {
    ("win32", "cpu"): ("llama-b13331-bin-win-cpu-x64.zip", 27313830,
                       "0bd6766ed70482cdc66a5cf51353df63129fdf85d85e963289ad05fcf413ff2f"),
    ("win32", "vulkan"): ("llama-b13331-bin-win-vulkan-x64.zip", 30545125,
                          "b57f05cb6a60f286764aeb308232b0afa639eac00a1d446a2bc3c8c9b5af49d7"),
    ("linux", "vulkan"): ("llama-b13331-bin-ubuntu-vulkan-x64.tar.gz", 28835513,
                          "e57c35533160f5f231a4b4041a66e1f2b9a15c26fd78a3eedff205256502e461"),
    ("linux", "cuda"): ("llama-b13331-bin-ubuntu-cuda-12.8-x64.tar.gz", 241604242,
                        "20c36da2674237cb4e5ab10b8a8310f2842c9e89cb683a024128003b5a0e2db9"),
    ("linux", "cpu"): ("llama-b13331-bin-ubuntu-x64.tar.gz", 24352138,
                       "08fc96b1721f3ab3126757ed58be1ffee2761411e1b2e439040fad1b5098e3cf"),
}  # fmt: skip
SMART_TURN = ("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-gpu.onnx", "models/turn")
USER_AGENT = "localive-installer"


class InstallError(RuntimeError):
    pass


def say(text: str) -> None:
    print(text, flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path: Path, size: int, digest: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest


def download(url: str, path: Path, size: int, digest: str, progress=None) -> Path:
    """Download ``url`` to ``path``, resuming a ``.part`` file, then check size and SHA-256.

    ``progress(done, size)`` is called as bytes arrive (the admin page's progress bar)."""
    if verified(path, size, digest):
        say(f"  ok  {path.name}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    done = part.stat().st_size if part.is_file() else 0
    if done > size:
        part.unlink()
        done = 0
    say(f"  ->  {path.name} ({size / 1e6:,.0f} Mo)".replace(",", " "))
    if done < size:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                       "Range": f"bytes={done}-"})  # fmt: skip
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                mode = "ab" if response.status == 206 else "wb"
                if mode == "wb":
                    done = 0
                with part.open(mode) as out:
                    while block := response.read(1 << 20):
                        out.write(block)
                        done += len(block)
                        if progress:
                            progress(done, size)
        except (OSError, http.client.HTTPException) as exc:
            raise InstallError(f"Téléchargement interrompu pour {path.name} ({exc}). "
                               "Le prochain essai reprendra le transfert.") from exc
    received = part.stat().st_size
    if received < size:
        raise InstallError(f"Téléchargement incomplet de {path.name} ({received}/{size} octets). "
                           "Le prochain essai reprendra le transfert.")
    if received != size or sha256(part) != digest:
        part.unlink()
        raise InstallError(f"Fichier corrompu (SHA-256 invalide) : {path.name}")
    part.replace(path)
    return path


def hub_file(repo: str, filename: str, folder: Path, progress=None) -> Path:
    """A Hugging Face file, checked against the size and SHA-256 published by the Hub."""
    api = f"https://huggingface.co/api/models/{repo}/tree/main"
    request = urllib.request.Request(api, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            tree = json.load(response)
    except OSError as exc:
        raise InstallError(f"Hugging Face injoignable ({repo}) : {exc}") from exc
    entry = next((e for e in tree if e.get("path") == filename), None)
    lfs = (entry or {}).get("lfs") or {}
    if not lfs.get("oid"):
        raise InstallError(f"Métadonnées Hugging Face introuvables : {repo}/{filename}")
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    return download(url, folder / filename, int(lfs["size"]), lfs["oid"], progress)


def nvidia_gpu() -> bool:
    if not shutil.which("nvidia-smi"):
        return False
    result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                            capture_output=True, text=True, check=False)  # fmt: skip
    return result.returncode == 0 and bool(result.stdout.strip())


def _llama_server(folder: Path) -> Path | None:
    name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    return next((p for p in folder.rglob(name) if p.is_file()), None)


def install_llama(config: Config, backend: str, device: str = "cpu") -> str:
    """llama.cpp for this platform; returns the llama_dir to use (relative to the project)."""
    tag = AUDIO_LLAMA_TAG
    system = "win32" if sys.platform == "win32" else "linux"
    if backend == "auto":
        current = config.path(config.brain.llama_dir)
        binary = current / ("llama-server.exe" if system == "win32" else "llama-server")
        if config.file.is_file() and binary.is_file():
            say(f"  ok  llama.cpp ({current})")
            return (current.relative_to(config.root).as_posix() if current.is_relative_to(
                config.root) else current.as_posix())
        backend = "cuda" if system == "linux" and device == "cuda" and not shutil.which(
            "vulkaninfo") else "vulkan"
        if config.file_values.get("brain", {}).get("llama_dir"):
            variant = current.name.removeprefix(f"{tag}-")
            if (system, variant) in LLAMA_AUDIO and current == config.path(
                f".runtime/llama/{tag}-{variant}"
            ):
                backend = variant
    key = (system, backend)
    if key not in LLAMA_AUDIO:
        raise InstallError(f"llama.cpp {backend} n'est pas proposé ici ({sys.platform}).")
    if key[0] == "linux" and platform.machine() not in ("x86_64", "AMD64"):
        raise InstallError("Linux x86-64 seulement pour l'instant.")
    return _unpack_llama(config, tag, backend)


def _unpack_llama(config: Config, tag: str, backend: str, progress=None) -> str:
    """Download and unpack llama.cpp ``tag`` (``backend`` variant) under .runtime/llama."""
    system = "win32" if sys.platform == "win32" else "linux"
    asset, size, digest = LLAMA_AUDIO[(system, backend)]
    target = config.path(f".runtime/llama/{tag}-{backend}")
    if _llama_server(target):
        say(f"  ok  llama.cpp {tag} ({backend})")
        return str(target.relative_to(config.root)).replace("\\", "/")
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{asset}"
    path = config.path(f".runtime/downloads/{asset}")
    archive = (download(url, path, size, digest) if progress is None
               else download(url, path, size, digest, progress))
    staging = target.with_name(target.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    if asset.endswith(".zip"):
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(staging)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(staging, filter="data")
    server = _llama_server(staging)
    if server is None:
        raise InstallError(f"llama-server absent de {asset}")
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(server.parent), str(target))  # binaries and their shared libraries
    shutil.rmtree(staging, ignore_errors=True)
    if sys.platform != "win32":
        for binary in target.iterdir():
            if binary.is_file() and not binary.suffix:
                binary.chmod(0o755)
    return str(target.relative_to(config.root)).replace("\\", "/")


def install_runtime(config: Config, tag: str, progress=None) -> str | None:
    """Download only the audio build for the configured platform and accelerator."""
    current = Path(config.brain.llama_dir).name
    if not current.startswith(tag + "-"):
        return None  # a manually chosen folder is left alone
    variant = current.removeprefix(tag + "-")
    system = "win32" if sys.platform == "win32" else "linux"
    if (system, variant) not in LLAMA_AUDIO:
        raise InstallError(f"llama.cpp {tag} ({variant}) indisponible sur {sys.platform}.")
    return _unpack_llama(config, tag, variant, progress)


def first_config(config: Config, device: str, llama_dir: str, *,
                 model: str = DEFAULT_ID) -> Config:
    """localive.toml for this machine, written once (later edited from the admin page)."""
    if config.file.is_file():
        return config
    values: dict = {"asr": {"model": "moondream/parakeet-ultra", "device": device}}
    if device == "cpu":
        try:
            from kestrel_kernels.ternary import ternary_gemm_ready

            if ternary_gemm_ready():
                values["asr"]["model"] = "moondream/parakeet-redux"
        except ImportError:
            pass
    values["brain"] = {"model": BY_ID[model].path, "llama_dir": llama_dir}
    values["turn"] = {"wait_for_reply": True}
    config.file.write_text(to_toml(values), encoding="utf-8")
    return load_config(config.file)


async def prepare_speech(config: Config, skip_voice: bool) -> None:
    """Only prepare the voice. Parakeet is loaded on demand, even on first install."""
    from . import hf
    from .tts import Synthesizer

    hf.configure(config)
    if not skip_voice:
        await Synthesizer(config).start()


def check_docker() -> str:
    docker = shutil.which("docker")
    if docker is None:
        return ("Docker absent : la recherche web (SearXNG) sera indisponible. Installez Docker "
                "(Docker Desktop sous Windows), Localive s'occupera du reste.")
    result = subprocess.run([docker, "info", "--format", "{{.ServerVersion}}"],
                            capture_output=True, text=True, check=False)  # fmt: skip
    if result.returncode != 0:
        return ("Docker est arrêté. Démarrez-le pour utiliser la recherche web. "
                "Sous Windows, Localive peut démarrer Docker Desktop à la demande.")
    return f"Docker {result.stdout.strip()} : SearXNG sera préparé à la demande d’un client."


def extra_brains(value: str) -> list[str]:
    """Comma-separated Realtime1 profiles or "all". First one wins on a new install."""
    names = [n.strip().lower() for n in value.split(",") if n.strip()]
    if names == ["all"]:
        return list(BY_ID)
    unknown = [n for n in names if n not in BY_ID]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"modèle inconnu : {', '.join(unknown)} (choix : {', '.join(BY_ID)}, all)")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(prog="localive.install", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="processeur de la transcription")
    parser.add_argument("--llama", choices=["auto", "vulkan", "cuda", "cpu"], default="auto",
                        help="moteur du cerveau (Vulkan : toutes les cartes graphiques)")
    parser.add_argument("--skip-voice", action="store_true",
                        help="ne pas préparer Phonon (accès Hugging Face pas encore réglé)")
    parser.add_argument("--models", type=extra_brains, default=[],
                        help="profils Realtime1 (le premier est utilisé à l’installation) : "
                             + ", ".join(BY_ID) + " (séparés par des virgules) ou all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="  %(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    config = load_config()
    device = args.device if args.device != "auto" else ("cuda" if nvidia_gpu() else "cpu")
    try:
        say(f"llama.cpp {AUDIO_LLAMA_TAG}")
        llama_dir = install_llama(config, args.llama, device)
        profiles = args.models or [BY_PATH.get(config.brain.model, BY_ID[DEFAULT_ID]).id]
        config = first_config(config, device, llama_dir, model=profiles[0])
        say(f"  Transcription facultative à la demande : {config.asr.model} / {config.asr.device}")
        fetched = set()
        for key in profiles:
            model = BY_ID[key]
            say(f"Realtime1 · {model.label}")
            for name in (model.file, *model.extras):
                if name not in fetched:
                    hub_file(model.repo, name, config.path(model.folder))
                    fetched.add(name)
        say("Smart Turn v3.2 (fin de tour)")
        repo, name, folder = SMART_TURN
        hub_file(repo, name, config.path(folder))
        if not args.skip_voice:
            say("Phonon 40m-fr (voix)")
        asyncio.run(prepare_speech(config, args.skip_voice))
    except InstallError as exc:
        say(f"\nErreur : {exc}")
        raise SystemExit(1) from exc
    except Exception as exc:  # noqa: BLE001 - the most common one deserves an explanation
        say(f"\nErreur : {exc}")
        say("Si Phonon refuse l'accès : acceptez ses conditions sur "
            "https://huggingface.co/gradium/phonon-40m-fr, puis connectez Hugging Face "
            "(hf auth login), ou relancez avec --skip-voice.")
        raise SystemExit(1) from exc
    say("Recherche web : " + check_docker())
    if args.skip_voice:
        say("\nVoix non préparée : connectez Hugging Face puis relancez l'installation.")


if __name__ == "__main__":
    main()
