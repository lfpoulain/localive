"""Settings of the admin page: schema, explanations, live application and ``localive.toml``.

Values marked ``restart`` are saved and take effect at the next start (models, ports,
engines); the others apply at once or at the next conversation. Secrets (tokens) are never
sent back to the page: it only learns whether one is set.
"""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .catalog import BY_PATH, CATALOG
from .config import Config, merge
from .engines import installed


@dataclass(frozen=True)
class Setting:
    key: str  # "section.name"
    label: str
    help: str = ""
    choices: tuple[str, ...] = ()
    restart: bool = False
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    unit: str = ""
    advanced: bool = False  # hidden until "Réglages avancés" is opened
    secret: bool = False  # never returned to the page
    dynamic: str = ""  # profiles with weights, encoder and runtime on disk


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    icon: str  # name of an icon of the admin page
    intro: str
    settings: tuple[Setting, ...]


PAGES: tuple[Section, ...] = (
    Section("turn", "Conversation", "voice", (
        "Réglez le micro et les deux voix que Cornelius peut demander à Phonon."), (
        Setting("turn.wait_for_reply", "Attendre la fin de la réponse avant de réécouter",
                "Localive ignore le micro pendant la réflexion, les appels d’outils et la lecture, "
                "y compris les annonces. Même « stop » est ignoré. Si vous désactivez ce réglage, "
                "Cornelius peut encore demander cette pause."),
        Setting("voice.female", "Voix féminine",
                "Ninon (par défaut), Tiphaine, Hélène, Noémie, Coralie, Maëlys, Orianne, Solène, "
                "Lilou… ou un fichier .safetensors.", restart=True),
        Setting("voice.male", "Voix masculine",
                "Lucien (par défaut), Arnaud, Augustin, Jules, Baptiste, Marius…", restart=True),
        Setting("voice.wait_notice", "Parler pendant une attente",
                "Après deux secondes sans réponse, la voix prononce une courte phrase. "
                "Si un outil attend encore son résultat, elle le signale. Une fois par demande."),
        Setting("turn.end_on_goodbye", "Raccrocher sur une formule de fin",
                "Realtime1 peut raccrocher sur un adieu explicite. Si Cornelius fournit son "
                "propre outil de fin, il garde la main."),
        Setting("voice.default", "Voix quand le client n'en choisit pas",
                "Les clients comme Cornelius imposent généralement la leur.",
                ("female", "male"), advanced=True),
        Setting("echo.enabled", "Annulation d'écho côté serveur", "Prise en compte à la "
                "prochaine conversation.", advanced=True),
        Setting("vad.threshold", "Sensibilité du micro",
                "Plus bas : capte les voix lointaines ou faibles, mais aussi plus de bruit. "
                "0,5 convient à la plupart des pièces.", minimum=0.2, maximum=0.9,
                step=0.05, advanced=True),
        Setting("turn.check_ms", "Pause avant de vérifier",
                "Plus court : répond plus vite, mais vérifie plus souvent.", minimum=100,
                maximum=800, step=20, unit="ms", advanced=True),
        Setting("turn.max_silence_ms", "Attente maximale si la phrase semble inachevée",
                "Ensuite, Cornelius vous invite à continuer.", minimum=600, maximum=6000,
                step=100, unit="ms", advanced=True),
        Setting("asr.enabled", "Transcrire les demandes avec Parakeet",
                "Par défaut pour les nouvelles sessions. Cornelius active automatiquement la "
                "transcription pour la mémoire du profil autorisé. Realtime1 répond sans attendre.",
                advanced=True),
        Setting("asr.device_vocabulary", "Vocabulaire des appareils pour les requêtes écrites",
                "Aide à reconnaître les alias Home Assistant dans les demandes textuelles.",
                advanced=True),
        Setting("asr.device", "Processeur de la transcription",
                "auto : la carte NVIDIA si elle est disponible, sinon le processeur.",
                ("auto", "cuda", "cpu"), restart=True, advanced=True),
        Setting("voice.threads", "Cœurs de calcul de la voix",
                "Commencez avec quatre cœurs.",
                minimum=1, maximum=32, step=1, restart=True, advanced=True),
    )),
    Section("brain", "Realtime1", "brain", (
        "Fish Audio et les versions françaises des Frères Poulain partagent le même "
        "encodeur audio. La transcription pour la mémoire de Cornelius est facultative."), (
        Setting("brain.model", "Modèle actif",
                "Choisissez une version installée, enregistrez puis redémarrez Localive.",
                restart=True, dynamic="gguf"),
        Setting("llm.enable_thinking", "Réflexion étendue",
                "Donne à Realtime1 du temps pour raisonner avant de répondre. Peut aider pour "
                "des calculs complexes. La réponse vocale arrive plus tard.", advanced=True),
        Setting("llm.temperature", "Créativité",
                "Bas (0,2) : réponses précises et stables. Plus haut : plus variées.", minimum=0,
                maximum=1.5, step=0.05, advanced=True),
        Setting("llm.max_tokens", "Longueur maximale d'une réponse",
                "Augmentez cette limite si une réponse longue se termine en pleine phrase.",
                minimum=64, maximum=4096, step=8, unit="jetons", advanced=True),
        Setting("llm.history_turns", "Échanges gardés en mémoire",
                "Le contexte est de toute façon réduit pour tenir dans le modèle.", minimum=1,
                maximum=50, step=1, advanced=True),
        Setting("llm.tool_timeout_s", "Délai maximal d'un outil de Cornelius",
                "Au-delà, Cornelius répond que l'outil n'a pas répondu (agent, Home Assistant "
                "lent…).", minimum=5, maximum=300, step=5, unit="s", advanced=True),
        Setting("brain.context", "Contexte",
                "Cornelius envoie de longues consignes et des outils : 24 576 jetons conseillés.",
                minimum=4096, maximum=131072, step=1024, unit="jetons",
                restart=True, advanced=True),
        Setting("brain.gpu_layers", "Couches sur la carte graphique",
                "99 : tout le modèle. Moins : une partie reste en mémoire vive (plus lent).",
                minimum=0, maximum=999, step=1, restart=True, advanced=True),
    )),
    Section("server", "Serveur", "shield", (
        "Pour un miroir sur une autre machine, utilisez une adresse réseau et un jeton."), (
        Setting("server.host", "Adresse d'écoute",
                "127.0.0.1 : cette machine seulement. 0.0.0.0 : tout le réseau local.",
                restart=True),
        Setting("server.port", "Port", "Ce port fait partie de l’adresse donnée à "
                "Cornelius.", minimum=1, maximum=65535, step=1, restart=True),
        Setting("server.api_key", "Jeton d'accès",
                "Vide : aucun jeton (déconseillé sur le réseau). Sinon, Cornelius doit l'envoyer "
                "comme clé API.", restart=True, secret=True),
        Setting("search.engine", "Recherche web",
                "off : Cornelius dit simplement qu'il ne peut pas vérifier.",
                ("searxng", "off")),
        Setting("search.managed", "Gérer SearXNG dans Docker",
                "Non : Localive utilise l'adresse ci-dessous telle quelle (votre propre SearXNG).",
                restart=True, advanced=True),
        Setting("search.url", "Adresse de SearXNG", "Le format JSON doit être activé.",
                restart=True, advanced=True),
        Setting("search.start_docker", "Démarrer Docker Desktop si besoin",
                "Sous Windows, lance Docker Desktop s’il est installé mais arrêté.",
                restart=True, advanced=True),
        Setting("huggingface.token", "Jeton Hugging Face",
                "Pour télécharger la voix Phonon (modèle à conditions). Vide : variable "
                "HF_TOKEN, puis `hf auth login`.", restart=True, secret=True, advanced=True),
        Setting("huggingface.offline", "Hors ligne",
                "Ne plus contacter Hugging Face : tous les modèles doivent être téléchargés.",
                restart=True, advanced=True),
    )),
)  # fmt: skip

ADMIN_KEYS = {s.key for page in PAGES for s in page.settings}
BY_KEY = {s.key: s for page in PAGES for s in page.settings}

def choices_for(setting: Setting, config: Config) -> tuple[list[str], dict[str, str]]:
    """Allowed values and their labels (models on disk are listed when the page asks)."""
    if not setting.dynamic:
        return list(setting.choices), {}
    labels = {m.path: m.label for m in CATALOG if installed(config, m)}
    return list(labels), labels


def _get(target: Any, key: str) -> Any:
    for part in key.split("."):
        target = getattr(target, part)
    return target


def _nest(key: str, value: Any) -> dict[str, Any]:
    """'a.b.c', v -> {'a': {'b': {'c': v}}}"""
    out: dict[str, Any] = {}
    *parents, last = key.split(".")
    node = out
    for part in parents:
        node = node.setdefault(part, {})
    node[last] = value
    return out


def _deep_update(target: dict[str, Any], values: dict[str, Any]) -> None:
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def schema(config: Config, restart_pending: set[str] | None = None) -> dict[str, Any]:
    defaults = Config()
    groups = []
    for section in PAGES:
        entries = []
        for s in section.settings:
            value, default = _get(config, s.key), _get(defaults, s.key)
            if restart_pending and s.key in restart_pending:
                section_name, key = s.key.split(".")
                value = config.file_values.get(section_name, {}).get(key, default)
            choices, labels = choices_for(s, config)
            entry = {
                "key": s.key, "label": s.label, "help": s.help, "choices": choices,
                "choice_labels": labels,
                "restart": s.restart, "min": s.minimum, "max": s.maximum, "step": s.step,
                "unit": s.unit, "advanced": s.advanced, "secret": s.secret, "dynamic": s.dynamic,
                "type": type(default).__name__, "value": value, "default": default,
            }  # fmt: skip
            if s.secret:  # the page only learns whether a secret is set
                entry.update(value="", default="", is_set=bool(value))
            entries.append(entry)
        groups.append({"id": section.id, "title": section.title, "icon": section.icon,
                       "intro": section.intro, "settings": entries})  # fmt: skip
    return {"file": str(config.file) if config.file else None, "groups": groups}


def apply(config: Config, changes: dict[str, Any]) -> dict[str, Any]:
    """Validate, apply what can be applied live, save everything. Returns a summary.

    A secret sent as an empty string is cleared: the page only sends secrets it changed."""
    unknown = [key for key in changes if key not in BY_KEY]
    if unknown:
        raise ValueError(f"Réglage inconnu : {', '.join(unknown)}")
    values = copy.deepcopy(config.file_values)
    updates = {}
    for key, value in changes.items():
        setting = BY_KEY[key]
        checked = setting.choices or setting.dynamic
        if checked and value not in choices_for(setting, config)[0]:
            raise ValueError(f"{setting.label} : valeur invalide")
        current = _get(config, key)
        if isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if isinstance(value, str):
            value = value.strip()
        if isinstance(value, int | float) and not isinstance(value, bool):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{setting.label} : nombre fini attendu")
            if setting.minimum is not None and value < setting.minimum:
                raise ValueError(f"{setting.label} : minimum {setting.minimum:g}")
            if setting.maximum is not None and value > setting.maximum:
                raise ValueError(f"{setting.label} : maximum {setting.maximum:g}")
        _deep_update(values, _nest(key, value))
        updates[key] = value
    return _commit(config, values, updates)


def reset(config: Config, keys: list[str]) -> dict[str, Any]:
    """Back to the default: the key is removed from localive.toml (not written as a value)."""
    unknown = [key for key in keys if key not in BY_KEY]
    if unknown:
        raise ValueError(f"Réglage inconnu : {', '.join(unknown)}")
    defaults = Config()
    values = copy.deepcopy(config.file_values)
    updates = {}
    if "brain.model" in keys and not installed(config, BY_PATH[defaults.brain.model]):
        raise ValueError("Téléchargez d’abord la version E192 dans Realtime1.")
    for key in keys:
        section, *rest = key.split(".")
        node = values.get(section)
        for part in rest[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(rest[-1], None)
        updates[key] = _get(defaults, key)
    return _commit(config, values, updates)


def _commit(config: Config, values: dict, updates: dict) -> dict[str, Any]:
    """Validate the complete next start, then publish to disk before changing live state."""
    candidate = Config(root=config.root, file=config.file)
    merge(candidate, values)
    candidate.finalize()
    values = {k: v for k, v in values.items() if v != {}}
    if config.file:
        path = config.file
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                         delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            temp_path.write_text(to_toml(values), encoding="utf-8")
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
    config.file_values = values
    live = {k: v for k, v in updates.items() if not BY_KEY[k].restart}
    for key, value in live.items():
        merge(config, _nest(key, value))
    pending = [k for k, v in updates.items() if BY_KEY[k].restart and _get(config, k) != v]
    return {"applied": sorted(live), "restart_required": sorted(pending)}


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(str(value), ensure_ascii=False)  # JSON escapes are valid TOML


def to_toml(values: dict[str, Any]) -> str:
    lines = ["# Écrit par Localive (page d'administration). Voir localive.toml.example.", ""]

    def table(prefix: str, data: dict[str, Any]) -> None:
        scalars = {k: v for k, v in data.items() if not isinstance(v, dict)}
        if scalars:
            lines.append(f"[{prefix}]")
            lines.extend(f"{k} = {_toml_value(v)}" for k, v in scalars.items())
            lines.append("")
        for key, value in data.items():
            if isinstance(value, dict):
                table(f"{prefix}.{key}", value)

    for section, data in values.items():
        if isinstance(data, dict):
            table(section, data)
    return "\n".join(lines)


def reference_markdown() -> str:
    """docs/reglages.md: every setting of the admin page, as a reference (kept in sync by a
    test; regenerate with ``python -m localive.settings > docs/reglages.md``)."""
    defaults = Config()

    def shown(setting: Setting) -> str:
        if setting.secret:
            return "*(secret)*"
        value = _get(defaults, setting.key)
        if isinstance(value, bool):
            return "oui" if value else "non"
        if value == "":
            return "*(vide)*"
        return f"`{value}`" + (f" {setting.unit}" if setting.unit else "")

    lines = [
        "# Réglages",
        "",
        "Tous les réglages de la page d'administration de Localive "
        "(<http://127.0.0.1:8787>), avec leur valeur par défaut. Ils sont enregistrés dans "
        "`localive.toml` (section et nom indiqués), que l'on peut aussi modifier à la main. "
        "La mention « Redémarrage » indique que la valeur s’applique au prochain démarrage.",
        "Une nouvelle installation active aussi `turn.wait_for_reply` dans le fichier TOML.",
        "",
        "*Page générée à partir du code : `python -m localive.settings > docs/reglages.md`.*",
    ]
    for section in PAGES:
        lines += ["", f"## {section.title}", "", section.intro, "",
                  "| Réglage | Clé | Par défaut | Description |", "|---|---|---|---|"]
        for setting in section.settings:
            notes = [setting.help] if setting.help else []
            if setting.choices:
                notes.append("Choix : " + ", ".join(f"`{c}`" for c in setting.choices) + ".")
            if setting.minimum is not None and setting.maximum is not None:
                notes.append(f"De {setting.minimum:g} à {setting.maximum:g}"
                             + (f" {setting.unit}" if setting.unit else "") + ".")
            if setting.restart:
                notes.append("Redémarrage.")
            if setting.advanced:
                notes.append("Avancé.")
            description = " ".join(notes).replace("|", "\\|")
            lines.append(f"| {setting.label} | `{setting.key}` | {shown(setting)} | "
                         f"{description} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(reference_markdown())
