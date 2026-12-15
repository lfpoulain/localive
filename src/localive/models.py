"""Verified Realtime1 downloads shared by the local administration and the installer."""

from __future__ import annotations

import asyncio
import logging

from . import install
from .catalog import BY_ID, CATALOG, Model
from .config import Config
from .engines import installed

log = logging.getLogger(__name__)


class Downloads:
    """One download at a time, in a thread; its progress is read by the admin page."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.progress: dict[str, dict] = {}
        self._task: asyncio.Task | None = None

    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    def _row(self, model: Model, current: str) -> dict:
        return {
            "id": model.id, "family": model.family, "label": model.label,
            "size_gb": model.size_gb, "note": model.note, "path": model.path,
            "installed": installed(self.config, model),
            "selected": model.path == current,
            **self.progress.get(model.id, {"state": "idle"}),
        }  # fmt: skip

    def listing(self) -> list[dict]:
        profile = self.config.brain.realtime_profile
        return [self._row(m, profile.path if profile else "") for m in CATALOG]

    def start(self, model_id: str) -> None:
        model = BY_ID.get(model_id)
        if model is None:
            raise ValueError(f"Modèle Realtime1 inconnu : {model_id}")
        if self.busy():
            raise RuntimeError("Un téléchargement est déjà en cours.")
        self.progress[model.id] = {"state": "downloading", "done": 0, "total": 0}
        self._task = asyncio.create_task(self._run(model))

    async def _run(self, model: Model) -> None:
        status = self.progress[model.id]

        def advance(done: int, total: int) -> None:  # called from the download thread
            status.update(done=done, total=total)
            if done >= total:
                status["state"] = "verifying"

        log.info("Téléchargement du modèle %s (%s)", model.label, model.file)
        try:
            for file in (model.file, *model.extras):  # the model, then its audio encoder
                status.update(state="downloading", done=0, total=0, file=file)
                await asyncio.to_thread(install.hub_file, model.repo, file,
                                        self.config.path(model.folder), advance)  # fmt: skip
            if model.runtime:  # the llama.cpp able to run it, of the brain's variant
                runtime = f"llama.cpp {model.runtime}"
                status.update(state="downloading", done=0, total=0, file=runtime)
                await asyncio.to_thread(install.install_runtime, self.config, model.runtime,
                                        advance)  # fmt: skip
            if not installed(self.config, model):
                raise install.InstallError("Moteur audio introuvable. Vérifiez brain.llama_dir.")
        except Exception as exc:  # noqa: BLE001 - shown on the page, the user can retry
            log.warning("Téléchargement de %s échoué : %s", model.label, exc)
            status.update(state="error", error=str(exc))
            return
        status.update(state="done")
        log.info("Modèle %s téléchargé : il est dans la liste de la page Realtime1", model.label)
