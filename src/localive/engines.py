"""Start, check and stop the single local Realtime1 server."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

from . import children
from .catalog import AUDIO_LLAMA_TAG, Model
from .config import Config

log = logging.getLogger(__name__)


class EngineError(RuntimeError):
    pass


def server_binary(config: Config, llama_dir: str) -> Path:
    return config.path(llama_dir) / ("llama-server.exe" if sys.platform == "win32"
                                     else "llama-server")  # fmt: skip


def installed(config: Config, model: Model) -> bool:
    """A profile is usable only with both the audio encoder and its server."""
    return (all(config.path(p).is_file() for p in model.paths)
            and server_binary(config, config.brain.llama_dir).is_file())


class Brain:
    """One llama-server child process; its log goes to ``.runtime/logs/brain.log``."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.spec = config.brain
        self.name = config.llm.model
        self.timeout = self.spec.startup_timeout
        self.url = f"http://127.0.0.1:{self.spec.port}"
        self.process: subprocess.Popen | None = None
        self._log_file = None
        self.hears_audio = False  # set once the server says it accepts audio (/props)
        self.projector = config.path(self.spec.realtime_profile.paths[1])

    def command(self) -> list[str]:
        spec = self.spec
        binary = server_binary(self.config, spec.llama_dir)
        model = self.config.path(spec.model)
        for required in (binary, model):
            if not required.is_file():
                raise EngineError(f"Missing file: {required} (run scripts/setup.ps1)")
        return [
            str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(spec.port),
            "-c", str(spec.context), "-ngl", str(spec.gpu_layers), "--reasoning", "off",
            "--no-webui",
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--mmproj", str(self.projector), "--parallel", "1",
        ]  # fmt: skip

    async def healthy(self, http: aiohttp.ClientSession) -> bool:
        try:
            async with http.get(self.url + "/health", timeout=aiohttp.ClientTimeout(total=2)) as r:
                return r.status == 200
        except (aiohttp.ClientError, TimeoutError, OSError):
            return False

    async def start(self, http: aiohttp.ClientSession) -> None:
        if not installed(self.config, self.spec.realtime_profile):
            raise EngineError("Encodeur, modèle ou moteur audio manquant. Ouvrez Realtime1 "
                              "pour compléter le téléchargement, puis redémarrez.")
        if await self.healthy(http):
            raise EngineError(f"Port {self.spec.port} déjà occupé")
        log.info("%s: starting %s", self.name, self.config.path(self.spec.model).name)
        self._spawn()
        deadline = time.monotonic() + self.timeout
        try:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise EngineError(
                        f"llama-server exited with code {self.process.returncode}; "
                        "see .runtime/logs/brain-*.log"
                    )
                if await self.healthy(http):
                    log.info("%s: ready on %s", self.name, self.url)
                    self._log_offload()
                    await self._probe_audio(http)
                    return
                await asyncio.sleep(0.5)
            raise EngineError(f"{self.name} was not ready after {self.timeout:.0f} s")
        except BaseException:
            self.stop()
            raise

    async def _probe_audio(self, http: aiohttp.ClientSession) -> None:
        """Check audio support before declaring the managed server ready."""
        try:
            async with http.get(self.url + "/props", timeout=aiohttp.ClientTimeout(total=5)) as r:
                props = await r.json(content_type=None) if r.status == 200 else {}
        except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
            props = {}
        modalities = props.get("modalities") if isinstance(props, dict) else None
        self.hears_audio = bool(isinstance(modalities, dict) and modalities.get("audio"))
        if not self.hears_audio:
            raise EngineError("Realtime1 n’accepte pas l’audio. Vérifiez l’encodeur et le moteur "
                              f"llama.cpp {AUDIO_LLAMA_TAG} dans Realtime1.")
        log.info("Realtime1 · écoute directe (%s)", self.projector.name)

    def _log_offload(self) -> None:
        """Report what this llama.cpp process actually loaded on the accelerator."""
        if not self._log_file:
            return
        try:
            with open(self._log_file.name, encoding="utf-8", errors="replace") as startup_log:
                startup = startup_log.read(256 * 1024)
        except OSError:
            return
        layers = re.search(r"offloaded (\d+/\d+) layers to GPU", startup)
        if layers:
            devices = re.findall(r"using device ([^\r\n]+?) - [\d.]+ MiB free", startup)
            log.info("%s · %s couches sur GPU (%s)", self.name, layers[1],
                     ", ".join(devices) or "llama.cpp")

    def _spawn(self) -> None:
        logs = self.config.path(".runtime/logs")
        logs.mkdir(parents=True, exist_ok=True)
        self._log_file = open(logs / f"brain-{self.name}.log", "wb")  # noqa: SIM115 - closed in stop()
        self.process = subprocess.Popen(
            self.command(),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=str(self.config.root),
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            preexec_fn=children.preexec(),  # noqa: PLW1509 - only sets the parent-death signal
        )
        children.bind(self.process)

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=5)
            if self.process.poll() is None:
                self.process.kill()
        self.process = None
        if self._log_file:
            self._log_file.close()
            self._log_file = None
