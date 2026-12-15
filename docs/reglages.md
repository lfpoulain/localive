# Réglages

Tous les réglages de la page d'administration de Localive (<http://127.0.0.1:8787>), avec leur valeur par défaut. Ils sont enregistrés dans `localive.toml` (section et nom indiqués), que l'on peut aussi modifier à la main. La mention « Redémarrage » indique que la valeur s’applique au prochain démarrage.
Une nouvelle installation active aussi `turn.wait_for_reply` dans le fichier TOML.

*Page générée à partir du code : `python -m localive.settings > docs/reglages.md`.*

## Conversation

Réglez le micro et les deux voix que Cornelius peut demander à Phonon.

| Réglage | Clé | Par défaut | Description |
|---|---|---|---|
| Attendre la fin de la réponse avant de réécouter | `turn.wait_for_reply` | non | Localive ignore le micro pendant la réflexion, les appels d’outils et la lecture, y compris les annonces. Même « stop » est ignoré. Si vous désactivez ce réglage, Cornelius peut encore demander cette pause. |
| Voix féminine | `voice.female` | `Ninon` | Ninon (par défaut), Tiphaine, Hélène, Noémie, Coralie, Maëlys, Orianne, Solène, Lilou… ou un fichier .safetensors. Redémarrage. |
| Voix masculine | `voice.male` | `Lucien` | Lucien (par défaut), Arnaud, Augustin, Jules, Baptiste, Marius… Redémarrage. |
| Parler pendant une attente | `voice.wait_notice` | non | Après deux secondes sans réponse, la voix prononce une courte phrase. Si un outil attend encore son résultat, elle le signale. Une fois par demande. |
| Raccrocher sur une formule de fin | `turn.end_on_goodbye` | non | Realtime1 peut raccrocher sur un adieu explicite. Si Cornelius fournit son propre outil de fin, il garde la main. |
| Voix quand le client n'en choisit pas | `voice.default` | `female` | Les clients comme Cornelius imposent généralement la leur. Choix : `female`, `male`. Avancé. |
| Annulation d'écho côté serveur | `echo.enabled` | non | Prise en compte à la prochaine conversation. Avancé. |
| Sensibilité du micro | `vad.threshold` | `0.5` | Plus bas : capte les voix lointaines ou faibles, mais aussi plus de bruit. 0,5 convient à la plupart des pièces. De 0.2 à 0.9. Avancé. |
| Pause avant de vérifier | `turn.check_ms` | `200` ms | Plus court : répond plus vite, mais vérifie plus souvent. De 100 à 800 ms. Avancé. |
| Attente maximale si la phrase semble inachevée | `turn.max_silence_ms` | `3000` ms | Ensuite, Cornelius vous invite à continuer. De 600 à 6000 ms. Avancé. |
| Transcrire les demandes avec Parakeet | `asr.enabled` | non | Par défaut pour les nouvelles sessions. Cornelius active automatiquement la transcription pour la mémoire du profil autorisé. Realtime1 répond sans attendre. Avancé. |
| Vocabulaire des appareils pour les requêtes écrites | `asr.device_vocabulary` | non | Aide à reconnaître les alias Home Assistant dans les demandes textuelles. Avancé. |
| Processeur de la transcription | `asr.device` | `auto` | auto : la carte NVIDIA si elle est disponible, sinon le processeur. Choix : `auto`, `cuda`, `cpu`. Redémarrage. Avancé. |
| Cœurs de calcul de la voix | `voice.threads` | `4` | Commencez avec quatre cœurs. De 1 à 32. Redémarrage. Avancé. |

## Realtime1

Fish Audio et les versions françaises des Frères Poulain partagent le même encodeur audio. La transcription pour la mémoire de Cornelius est facultative.

| Réglage | Clé | Par défaut | Description |
|---|---|---|---|
| Modèle actif | `brain.model` | `models/Realtime1-Mini-Thinker/Realtime1-Mini-Thinker-FR-E192-IQ2_S.gguf` | Choisissez une version installée, enregistrez puis redémarrez Localive. Redémarrage. |
| Réflexion étendue | `llm.enable_thinking` | non | Donne à Realtime1 du temps pour raisonner avant de répondre. Peut aider pour des calculs complexes. La réponse vocale arrive plus tard. Avancé. |
| Créativité | `llm.temperature` | `0.6` | Bas (0,2) : réponses précises et stables. Plus haut : plus variées. De 0 à 1.5. Avancé. |
| Longueur maximale d'une réponse | `llm.max_tokens` | `600` jetons | Augmentez cette limite si une réponse longue se termine en pleine phrase. De 64 à 4096 jetons. Avancé. |
| Échanges gardés en mémoire | `llm.history_turns` | `12` | Le contexte est de toute façon réduit pour tenir dans le modèle. De 1 à 50. Avancé. |
| Délai maximal d'un outil de Cornelius | `llm.tool_timeout_s` | `60.0` s | Au-delà, Cornelius répond que l'outil n'a pas répondu (agent, Home Assistant lent…). De 5 à 300 s. Avancé. |
| Contexte | `brain.context` | `24576` jetons | Cornelius envoie de longues consignes et des outils : 24 576 jetons conseillés. De 4096 à 131072 jetons. Redémarrage. Avancé. |
| Couches sur la carte graphique | `brain.gpu_layers` | `99` | 99 : tout le modèle. Moins : une partie reste en mémoire vive (plus lent). De 0 à 999. Redémarrage. Avancé. |

## Serveur

Pour un miroir sur une autre machine, utilisez une adresse réseau et un jeton.

| Réglage | Clé | Par défaut | Description |
|---|---|---|---|
| Adresse d'écoute | `server.host` | `127.0.0.1` | 127.0.0.1 : cette machine seulement. 0.0.0.0 : tout le réseau local. Redémarrage. |
| Port | `server.port` | `8787` | Ce port fait partie de l’adresse donnée à Cornelius. De 1 à 65535. Redémarrage. |
| Jeton d'accès | `server.api_key` | *(secret)* | Vide : aucun jeton (déconseillé sur le réseau). Sinon, Cornelius doit l'envoyer comme clé API. Redémarrage. |
| Recherche web | `search.engine` | `searxng` | off : Cornelius dit simplement qu'il ne peut pas vérifier. Choix : `searxng`, `off`. |
| Gérer SearXNG dans Docker | `search.managed` | oui | Non : Localive utilise l'adresse ci-dessous telle quelle (votre propre SearXNG). Redémarrage. Avancé. |
| Adresse de SearXNG | `search.url` | `http://127.0.0.1:8888` | Le format JSON doit être activé. Redémarrage. Avancé. |
| Démarrer Docker Desktop si besoin | `search.start_docker` | oui | Sous Windows, lance Docker Desktop s’il est installé mais arrêté. Redémarrage. Avancé. |
| Jeton Hugging Face | `huggingface.token` | *(secret)* | Pour télécharger la voix Phonon (modèle à conditions). Vide : variable HF_TOKEN, puis `hf auth login`. Redémarrage. Avancé. |
| Hors ligne | `huggingface.offline` | non | Ne plus contacter Hugging Face : tous les modèles doivent être téléchargés. Redémarrage. Avancé. |
