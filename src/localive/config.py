"""Settings: built-in defaults, optionally overridden by a ``localive.toml`` file.

Realtime1 hears the request, Parakeet supplies transcripts and Phonon speaks the reply.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from .catalog import AUDIO_LLAMA_TAG as AUDIO_LLAMA_TAG
from .catalog import BY_PATH, REALTIME1, Model

log = logging.getLogger(__name__)


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    api_key: str = ""  # when set, clients must send "Authorization: Bearer <api_key>"


@dataclass
class VoiceConfig:
    language: str = "fr"
    default: str = "female"  # when the client does not ask for a voice: female | male
    female: str = "Ninon"  # gradium/phonon-voices catalog name or id, or a .safetensors file
    male: str = "Lucien"
    wait_notice: bool = False
    # OpenAI Live voice names (sent by Cornelius) spoken with the male voice; others: female.
    male_names: list[str] = field(
        default_factory=lambda: [
            "ash", "ballad", "cedar", "echo", "verse", "onyx", "fable", "sillage",
        ]
    )
    model: str = "hf://gradium/phonon-40m-fr"  # Phonon checkpoint (gated: accept its terms)
    threads: int = 4  # Phonon CPU threads; more is slower (measured on an i9-13900K)


@dataclass
class AsrConfig:
    enabled: bool = False  # session.localive.transcription takes precedence
    model: str = "moondream/parakeet-ultra"
    device: str = "auto"  # auto | cuda | cpu
    device_vocabulary: bool = False


@dataclass
class VadConfig:
    threshold: float = 0.5
    silence_ms: int = 600
    min_speech_ms: int = 160
    preroll_ms: int = 300
    max_utterance_s: float = 25.0
    barge_in_ms: int = 350  # speech needed before the assistant may be interrupted
    duck_early_level: float = 0.4  # voice volume as soon as a voice is heard over it
    duck_level: float = 0.12  # volume once it is a person (not its own echo), while listening


@dataclass
class EchoConfig:
    """Server-side echo cancellation (WebRTC AEC3) using the voice Localive sends as reference.

    Off by default. Enable when the client does not already handle room echo."""

    enabled: bool = False
    # False: the cleaned signal only drives detection (Silero, Smart Turn, barge-in) and
    # Realtime1 hears the untouched mic. True: it hears the cleaned signal too (measured
    # worse: AEC3 damages the user's voice when both speak at once).
    clean_transcription: bool = False
    noise_suppression: bool = False  # may hurt transcription: measure before enabling
    high_pass_filter: bool = True
    auto_gain_control: bool = False
    delay_hint_ms: int = 100  # initial guess; AEC3 estimates the real delay by itself


@dataclass
class TurnConfig:
    """Semantic end of turn (Pipecat Smart Turn v3.2) on top of the silence detector."""

    enabled: bool = True
    end_on_goodbye: bool = False
    assistant_name: str = "Cornelius"  # optional name in a farewell
    wait_for_reply: bool = False  # half duplex through the end of playback
    model: str = "models/turn/smart-turn-v3.2-gpu.onnx"  # fp32 file; runs on the CPU (~55 ms)
    threads: int = 2  # FP32: ~32 ms on Ryzen AI 9 HX 370, without quantization quality loss
    check_ms: int = 200  # first pause long enough to ask "has the user finished?"
    threshold: float = 0.5
    max_silence_ms: int = 3000  # unfinished ("mets un minuteur de…"): wait this long (Pipecat: 3s)
    over_silence_ms: int = 700  # speaking over the assistant: end of sentence after this pause


DEFAULT_BRAIN = REALTIME1.path
AUDIO_RUNTIME = f".runtime/llama/{AUDIO_LLAMA_TAG}-vulkan"

@dataclass
class LlmConfig:
    model = "realtime1"  # fixed Live delegation id, not a configurable field
    enable_thinking: bool = False
    temperature: float = 0.6
    max_tokens: int = 600
    history_turns: int = 12
    tool_timeout_s: float = 60.0


@dataclass
class SearchConfig:
    engine: str = "searxng"  # searxng | off ; used when the client declares web_search
    url: str = "http://127.0.0.1:8888"
    managed: bool = True  # Localive runs SearXNG in Docker (local URL only)
    image: str = "searxng/searxng:latest"
    container: str = "localive-searxng"
    start_docker: bool = True  # Windows: start Docker Desktop if installed but stopped
    language: str = "fr-FR"
    max_results: int = 5
    timeout_s: float = 6.0


@dataclass
class HuggingFaceConfig:
    # For gated downloads (Phonon 40m). Prefer the HF_TOKEN environment variable or a Docker
    # secret (HF_TOKEN_FILE); the saved `hf auth login` token is used when both are empty.
    token: str = ""
    cache: str = "models/hf"
    offline: bool = False  # never contact the Hub: everything must already be in the cache


@dataclass
class BrainConfig:
    llama_dir: str = AUDIO_RUNTIME
    model: str = DEFAULT_BRAIN
    port: int = 8081
    context: int = 24576  # Cornelius sends long instructions and ~20 tool schemas
    gpu_layers: int = 99
    startup_timeout: float = 180.0

    @property
    def realtime_profile(self) -> Model:
        try:
            return BY_PATH[self.model]
        except KeyError as exc:
            raise ValueError(f"Profil Realtime1 inconnu : {self.model}") from exc


@dataclass
class Config:
    root: Path = field(default_factory=Path.cwd)
    file: Path | None = None  # the TOML file settings are saved to
    file_values: dict[str, Any] = field(default_factory=dict)  # what that file sets
    server: ServerConfig = field(default_factory=ServerConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    echo: EchoConfig = field(default_factory=EchoConfig)
    turn: TurnConfig = field(default_factory=TurnConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    huggingface: HuggingFaceConfig = field(default_factory=HuggingFaceConfig)

    def path(self, value: str) -> Path:
        """Resolve a configured path relative to the project root."""
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else self.root / candidate

    def gender(self, requested: str | None) -> str:
        """OpenAI voice name (or female/male) -> the local voice gender."""
        if requested in {"female", "male"}:
            return requested
        if not requested:
            return self.voice.default
        return "male" if requested.lower() in self.voice.male_names else "female"

    def finalize(self) -> Config:
        if self.voice.default not in {"female", "male"}:
            raise ValueError("voice.default must be 'female' or 'male'")
        if self.asr.device not in {"auto", "cuda", "cpu"}:
            raise ValueError("asr.device must be auto, cuda or cpu")
        if self.turn.threads < 1:
            raise ValueError("turn.threads must be positive")
        if self.search.engine not in {"searxng", "off"}:
            raise ValueError("search.engine must be 'searxng' or 'off'")
        if not 1 <= self.brain.port <= 65535 or self.brain.port == self.server.port:
            raise ValueError("Le moteur Realtime1 doit avoir un port valide distinct du serveur.")
        if self.brain.model not in BY_PATH:
            raise ValueError(f"Profil Realtime1 inconnu : {self.brain.model}")
        return self


INTERNAL = {"root", "file", "file_values"}


def merge(target: Any, values: dict[str, Any], prefix: str = "") -> None:
    """Validate ``values`` (a TOML-like dict) and set them on the dataclass ``target``."""
    known = {f.name: f for f in fields(target)}
    for key, value in values.items():
        if key not in known or key in INTERNAL:
            raise ValueError(f"Unknown setting: {prefix}{key}")
        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"[{prefix}{key}] must be a table")
            merge(current, value, f"{prefix}{key}.")
        else:
            expected = type(current)
            if expected is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
                raise ValueError(f"{prefix}{key} must be of type {expected.__name__}")
            setattr(target, key, value)


# Ignore retired model sections in configurations saved by older versions.
LEGACY_SECTIONS = ("alt_brain", "alt_brain_2", "expert", "routing", "decision")
RETIRED_KEYS = {
    "brain": ("backend", "external_url", "external_model", "ollama_context", "managed",
              "audio_input", "reasoning_level", "extra_args"),
    "llm": ("model", "url", "api_key", "lmstudio_reasoning", "upstream_model",
            "no_thinking", "ollama_context"),
    "turn": ("goodbye_mode",),
}


def _migrate(values: dict) -> None:
    """Upgrade in memory. An explicit settings save persists the new format."""
    decision = values.get("decision")
    if isinstance(decision, dict) and isinstance(decision.get("assistant_name"), str):
        turn = values.setdefault("turn", {})
        if isinstance(turn, dict):
            turn.setdefault("assistant_name", decision["assistant_name"])
    for section in LEGACY_SECTIONS:
        if values.pop(section, None) is not None:
            log.info("[%s] ignoré, réglage retiré de Localive", section)
    for section, keys in RETIRED_KEYS.items():
        table = values.get(section)
        if isinstance(table, dict):
            for key in keys:
                table.pop(key, None)
    brain = values.get("brain")
    if isinstance(brain, dict):
        model = brain.get("model", DEFAULT_BRAIN)
        if isinstance(model, str) and model not in BY_PATH:
            log.warning("Ancien modèle non pris en charge. Sélection de Realtime1 LFP E192.")
            brain["model"] = DEFAULT_BRAIN
        folder = brain.get("llama_dir")
        if isinstance(folder, str) and folder.startswith(".runtime/llama/b11960-"):
            brain["llama_dir"] = folder.replace("b11960", AUDIO_LLAMA_TAG, 1)


def load_config(path: str | Path | None = None) -> Config:
    """Load ``path``, or ``./localive.toml`` when it exists, over the defaults."""
    file = Path(path) if path else Path.cwd() / "localive.toml"
    config = Config(root=file.parent.resolve() if path else Path.cwd(), file=file)
    if file.is_file():
        # utf-8-sig: Notepad and Windows PowerShell 5 save UTF-8 with a BOM, which TOML rejects.
        config.file_values = tomllib.loads(file.read_text(encoding="utf-8-sig"))
        _migrate(config.file_values)
        merge(config, config.file_values)
        log.info("Configuration: %s", file)
    elif path:
        raise FileNotFoundError(f"Configuration file not found: {file}")
    return config
