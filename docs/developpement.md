# Développement

## Tests

Dans le dépôt, ajoutez les dépendances de développement à l’environnement créé par
l’installeur. Sous Linux, remplacez `.venv\Scripts\python.exe` par `.venv/bin/python`.

```powershell
uv pip install --python .venv\Scripts\python.exe -e '.[dev]'
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check src tests
node --test tests/admin-ui.test.cjs
```

Les tests n'utilisent ni carte graphique ni modèle : transcription, cerveau et voix sont simulés,
sauf Silero (fourni) et le transport WebRTC, testé de bout en bout avec aiortc dans le rôle du
navigateur. `docs/reglages.md` est généré à partir du code :
`python -m localive.settings > docs/reglages.md` (un test vérifie qu'il est à jour).

Pour vérifier la chaîne vocale, lancez le serveur, puis utilisez le [client WAV](protocole.md#essayer-avec-un-fichier-wav). Les tests bloquent séparément Smart Turn et Parakeet. Le premier empêche l’exécution prématurée d’un outil. Le second laisse l’appel, la lecture et la réouverture du micro se terminer.

## Bancs de mesure

| Banc | Mesure |
|---|---|
| `scripts/live_client.py --profile cornelius` | Requête audio complète en WebSocket, outils simulés et mesures du premier son |
| `bench/prompts/run.py` | Questions textuelles et consignes de Cornelius sur le serveur Realtime1 actif, avec des résultats d’outils et une voix simulés |
| `bench/turn/` | Smart Turn contre la règle du silence, sur des extraits complets et coupés |
| `bench/echo/run.py` | Annulation d'écho (AEC3) sur écho simulé |

`bench/prompts/cornelius_session.json` est produit par le code de Cornelius
(`liveConfiguration` de `server/live/configuration.ts`) : le régénérer quand ses consignes
changent.

## Structure

```
src/localive/
  server.py     HTTP, WebSocket Live, WebRTC, administration (API)
  webrtc.py     transport WebRTC compatible OpenAI (aiortc)
  live.py       cycle de session, protocole Live et orchestration des tours
  microphone.py écoute, fin de parole et envoi de l’audio à Realtime1
  transcription.py file indépendante de transcription pour Cornelius
  playback.py   synthèse par phrase, lecture cadencée et sous-titres
  live_tools.py schémas, délégations, appels et résultats des outils
  replies.py    contexte, anticipation et génération avec Realtime1
  llm.py        flux de texte et d’appels structurés du serveur local
  searxng.py    SearXNG dans Docker, géré par Localive
  settings.py   réglages expliqués de l'administration, localive.toml
  install.py    installeur commun Windows / Linux
  asr.py        Parakeet (Photon)        tts.py    Phonon (ptts)
  turn.py       Smart Turn               vad.py    Silero v5
  echo.py       WebRTC AEC3              engines.py  llama-server
  static/       administration (HTML, CSS, JS, polices)
scripts/        setup.ps1, start.ps1, install-linux.sh, start.sh, live_client.py
```

`scripts/live_client.py` joue des fichiers WAV dans une vraie session Live et enregistre la
réponse : pratique pour un essai sans Cornelius.
