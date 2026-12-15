# Mesures

## Combien coûte le tri des outils sur le HX 470 ?

Avec 18 outils et d3-mini Q8_0 déjà chargé, **le tri prend de 500 à 649 ms** selon la longueur de l’historique. Le tableau donne la médiane de trois demandes par case (lumière, carburant, conversation), rejouées sur la Radeon 890M le 25 novembre 2026.

| Texte du tour précédent | Avant optimisation | Localive 0.3.1 |
|---|---:|---:|
| Aucun | 593 ms | 500 ms |
| 200 caractères | 669 ms | 572 ms |
| 450 caractères | 765 ms | 649 ms |

Le chronomètre couvre la première décision de d3 après transcription. La génération de Qwen, l’exécution des outils, la voix et une éventuelle confirmation de raccrochage ajoutent leur propre délai. Sur un autre catalogue de 18 outils, la médiane est passée de 593 à 492 ms sur 62 formulations. Qwen a reçu tous les outils nécessaires dans les 52 demandes qui en exigeaient.

## Quand envoyer directement les outils à Qwen ?

Sur une RTX 4090 dont la mémoire dédiée était déjà très occupée, une demande d’heure avec trois petits outils a donné son premier audio en **1,01 s en accès direct**, contre **2,28 s avec tri** (médianes de trois sessions, depuis la fin de parole). Localive transmet donc les petits catalogues directement. Il trie à partir de six outils, ou dès deux si leurs schémas totalisent au moins 3 072 octets.

## Écoute directe : que donne Realtime1-Mini-Thinker FR ?

Mesures du 15 décembre 2026 sur une RTX 4090, avec les consignes et 21 outils de Cornelius et une
créativité de 0,6. Les phrases audio sont des enregistrements réels et des phrases dites par la voix
française de Windows.

**Le modèle seul**, par l’API temps réel de llama.cpp (délai entre la fin de la phrase et le premier
mot ou l’outil) :

| | FR E192 (10,3 Go) | FR Light E128 (7,5 Go) |
|---|---:|---:|
| Bon outil appelé (lumière, rappel, météo, heure) | 24 sur 24 | 32 sur 32 |
| « Sept fois six » juste | 4 sur 6 | 8 sur 8 |
| « Dix-sept fois vingt-trois » juste | 0 sur 6 | 2 sur 8 |
| Délai médian | 0,16 s | 0,16 s |

**Dans Localive, de bout en bout** avec FR E192 (fin de phrase, écoute directe, voix Phonon) : le
premier son arrive **0,79 à 1,07 s** après la fin de la phrase quand Smart Turn conclut dès la
première pause et que la réponse anticipée est gardée, et **1,3 à 2,1 s** quand il attend la fin du
silence. Les outils ont été appelés à chaque fois qu’il le fallait, et jamais pour une question de
connaissances. Le cerveau lit environ 8 300 jetons par seconde en Vulkan (10 100 en CUDA) et en
écrit environ 190 : les consignes complètes de Cornelius sont lues en 1,2 à 2,6 s au premier tour,
puis gardées en cache.

À 0,8 de créativité, ou avec des consignes très courtes, le modèle annonce parfois une action sans
appeler l’outil : gardez 0,6 et des consignes détaillées. Comment ces versions sont faites :
[fiche du modèle](https://huggingface.co/lfpoulain/Realtime1-Mini-Thinker-FR-GGUF).

## Mesurer votre installation

Avec l’environnement Python activé et le serveur prêt, envoyez le même WAV pour chaque réglage.

```sh
python scripts/live_client.py --url ws://127.0.0.1:8787/live --report mesures.json --save reponse.wav tests/fixtures/wake_calculation.wav
```

Dans le rapport, `audio_ready_latency_ms` va de la fin de parole estimée au premier audio prêt côté serveur. `tool_routing_ms` isole le tri. Pour comparer deux réglages de routage, utilisez le même catalogue d’outils et mesurez séparément le premier tour et les suivants.

[Profil matériel du HX 470](installation.md#radeon-890m-du-ryzen-ai-9-hx-470) · [Bancs de test](developpement.md) · [Rapport détaillé de la version 0.3.1](https://github.com/lfpoulain/localive/blob/81d1bde0e5535129cfd4e70f1d365e6a6c46241f/docs/mesures.md)
