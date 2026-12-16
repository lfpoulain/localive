"""Realtime1 profiles shared by the installer and the administration API."""

from __future__ import annotations

from dataclasses import dataclass

REALTIME1_FOLDER = "models/Realtime1-Mini-Thinker"
REALTIME1_ENCODER = "mmproj-Realtime1-Mini-Thinker-Q8_0.gguf"
AUDIO_LLAMA_TAG = "b13331"
FR_REPO = "lfpoulain/Realtime1-Mini-Thinker-FR-GGUF"


@dataclass(frozen=True)
class Model:
    id: str
    label: str
    size_gb: float  # model plus shared encoder
    note: str
    repo: str
    file: str
    folder: str = REALTIME1_FOLDER
    extras: tuple[str, ...] = (REALTIME1_ENCODER,)
    runtime: str = AUDIO_LLAMA_TAG
    family: str = "Fish Audio"

    @property
    def path(self) -> str:
        return f"{self.folder}/{self.file}"

    @property
    def paths(self) -> tuple[str, ...]:
        return (self.path, *(f"{self.folder}/{extra}" for extra in self.extras))


REALTIME1 = Model(
    "realtime1-fr", "LFP · Français E192", 11.0,
    "Conseillé pour Cornelius. 192 experts calibrés en français. Environ 12,8 Go de mémoire vidéo.",
    FR_REPO, "Realtime1-Mini-Thinker-FR-E192-IQ2_S.gguf",
)
REALTIME1_LIGHT = Model(
    "realtime1-fr-light", "LFP · Français Light E128", 8.2,
    "8 experts actifs sur 128 par jeton. Environ 9,6 Go de mémoire vidéo.",
    FR_REPO, "Realtime1-Mini-Thinker-FR-Light-E128-IQ2_S.gguf",
)
REALTIME1_LIGHT_K6 = Model(
    "realtime1-fr-light-k6", "LFP · Français Light E128-K6", 8.2,
    "Expérimental. 6 experts actifs sur 128 par jeton. Environ 9,9 Go de mémoire vidéo.",
    FR_REPO, "Realtime1-Mini-Thinker-FR-Light-E128-K6-IQ2_S.gguf",
)
REALTIME1_FULL = Model(
    "realtime1-mini-thinker", "Fish Audio · Original Q4_K_M", 21.3,
    "Version complète de référence. 256 experts et environ 21 Go de mémoire vidéo.",
    "ggml-org/Realtime1-Mini-Thinker-GGUF", "Realtime1-Mini-Thinker-Q4_K_M.gguf",
)
CATALOG = (REALTIME1, REALTIME1_LIGHT, REALTIME1_LIGHT_K6, REALTIME1_FULL)
BY_ID = {m.id: m for m in CATALOG}
BY_PATH = {m.path: m for m in CATALOG}
DEFAULT_ID = REALTIME1.id
