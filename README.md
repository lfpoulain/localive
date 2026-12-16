<div align="center">

<img src="docs/assets/banniere.svg" alt="Localive, passerelle vocale pour Cornelius" width="100%" />

<h3>Localive 1.0 · Serveur vocal local pour Cornelius et vos applications</h3>

<p><a href="docs/installation.md">Installation</a> · <a href="docs/installation.md#passer-à-localive-10">Mise à jour</a> · <a href="docs/cornelius.md">Brancher Cornelius</a> · <a href="docs/protocole.md">API Live</a> · <a href="CHANGELOG.md">Nouveautés</a></p>

</div>

Localive relie le miroir et les satellites de Cornelius à **Realtime1-Mini-Thinker** de Fish Audio. Le modèle reçoit directement la voix et les outils de Cornelius. **Phonon** (`ptts` 0.9) lit la réponse sur le processeur avec Ninon ou Lucien. Quand le profil autorise la [mémoire de Cornelius](docs/cornelius.md#mémoire-de-cornelius), Parakeet transcrit les demandes en parallèle. Les clients WebRTC et WebSocket utilisent la même logique de conversation.

La version française **LFP E192** est proposée par défaut. La page **Realtime1** propose aussi [LFP Light E128 et E128-K6](https://huggingface.co/lfpoulain/Realtime1-Mini-Thinker-FR-GGUF) et la version originale de Fish Audio. [Tailles et installation](docs/installation.md#choisir-realtime1)

Quand Cornelius est seul en conversation, sa case **Attendre la réponse avant de réécouter** suffit. À plusieurs, le réglage de Localive dans **Conversation** peut imposer la pause à tous les clients. Il est activé à la première installation. [Fonctionnement du micro](docs/protocole.md#attendre-la-réponse-avant-de-réécouter)

> [!IMPORTANT]
> **Vous utilisez déjà Localive 0.x ?** La version 1.0 prend uniquement en charge Realtime1 en local. Sauvegardez vos réglages puis [suivez la procédure de mise à jour](docs/installation.md#passer-à-localive-10) pour installer le moteur audio et actualiser les voix.

## 🚀 Démarrer

Prévoyez environ 13 Go pour les modèles avec E192, en plus de l’environnement Python. Sous Windows, installez `uv` avec `winget install --id=astral-sh.uv -e`, puis rouvrez PowerShell.

> **Avant l’installation : un compte Hugging Face.** La voix Phonon est un modèle « à conditions ». Acceptez-les une fois sur [la page de Phonon](https://huggingface.co/gradium/phonon-40m-fr) avec votre compte Hugging Face (gratuit). L’installation télécharge Phonon avec ce compte : si elle s’arrête sur une demande de jeton, connectez-le (`.venv\Scripts\hf.exe auth login`, ou la variable `HF_TOKEN`) et relancez-la, ce qui est déjà téléchargé est gardé. [Les étapes](docs/installation.md#avant-de-commencer--la-voix-phonon) · [Installation sous Linux](docs/installation.md#linux)

```powershell
git clone https://github.com/lfpoulain/localive.git
cd localive
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

Double-cliquez sur **Lancer Localive.cmd**. Dans [l’administration locale](http://127.0.0.1:8787), attendez que le serveur soit prêt.

| Pour essayer sur la même machine | Adresse |
|---|---|
| Dans Cornelius, champ **Serveur Live** | `http://127.0.0.1:8787/v1` |
| Depuis votre client WebSocket | `ws://127.0.0.1:8787/live` |

Pour entendre une première réponse sans écrire de client, envoyez le [WAV de démonstration](docs/protocole.md#essayer-avec-un-fichier-wav). Pour connecter le miroir depuis une autre machine, suivez le [guide réseau de Cornelius](docs/cornelius.md).

## 🔒 Confidentialité

Par défaut, la voix et les réponses sont traitées sur votre machine. Le journal courant indique les délais et le nom des outils. Le mode de diagnostic `-v` peut aussi enregistrer les transcriptions, arguments et résultats. Le cache local conserve les consignes et les définitions d’outils du dernier démarrage de conversation. Photon transmet des statistiques techniques à `api.moondream.ai`, sans audio ni texte. Si elle est activée, la recherche web transmet les requêtes aux moteurs configurés dans SearXNG.

## 📜 Licence

Le code est distribué sous [PolyForm Noncommercial 1.0.0](LICENSE). Les modèles ont leurs propres conditions.

<details>
<summary>Licences des composants</summary>

| Modèle | Rôle | Licence |
|---|---|---|
| [Phonon 40m-fr](https://huggingface.co/gradium/phonon-40m-fr) | Voix | CC BY-NC 4.0, à conditions |
| [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) via Photon | Transcription facultative | Poids CC BY 4.0, moteur Photon et noyaux CUDA propriétaires (M87 Labs) |
| [Realtime1-Mini-Thinker](https://huggingface.co/ggml-org/Realtime1-Mini-Thinker-GGUF) et [versions LFP](https://huggingface.co/lfpoulain/Realtime1-Mini-Thinker-FR-GGUF) | Conversation et appels d’outils | Fish Audio Community License 1.1 |
| [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) | Fin de tour | BSD 2-Clause |
| [Silero VAD v5](https://github.com/snakers4/silero-vad) | Détection de voix | MIT (fourni dans `src/localive/assets`) |
| [SearXNG](https://github.com/searxng/searxng) | Recherche web | AGPL-3.0 (image Docker officielle, non modifiée) |

Polices de l'administration : DM Sans, DM Mono et Epilogue, sous SIL Open Font License.

</details>

[Documentation](docs/README.md) · [Cornelius](https://github.com/lfpoulain/Cornelius) · Les Frères Poulain
