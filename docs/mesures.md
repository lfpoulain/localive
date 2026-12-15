# Mesures de Localive 1.0

## Délai du premier son

Contrôle du 15 décembre 2026 sous Windows sur Core i9-13900K et RTX 4090, avec
**Realtime1 LFP E192**, Smart Turn, Phonon 0.9.0 sur CPU et Parakeet désactivé.
Le client WebSocket local a envoyé deux enregistrements à la suite dans une même
session avec le profil de démonstration `cornelius`.

| Demande | Réponse observée | Premier audio prêt sur le serveur | Premier audio reçu par le client |
|---|---|---:|---:|
| `wake_clock.wav` | Appel de l’outil de démonstration `clock__read` | 1 006 ms | 1 094 ms |
| `wake_calculation.wav` | « Quarante-deux » sans outil | 756 ms | 797 ms |

Il s’agit d’un passage par demande. Le serveur estime la fin de parole et le
client repère le dernier échantillon audible du WAV. Ces deux mesures excluent
la restitution par le haut-parleur. [Autres vérifications avec Cornelius](audit-cornelius.md#vérifications-réalisées)

## Comparaison des profils français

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
python scripts/live_client.py --profile cornelius --url ws://127.0.0.1:8787/live --report mesures.json --save reponse.wav tests/fixtures/wake_clock.wav tests/fixtures/wake_calculation.wav
```

Dans le rapport, `turns[].audio_ready_latency_ms` donne le délai côté serveur et
`client_audio[].first_sound_ms` le délai côté client. Pour comparer deux profils,
utilisez les mêmes enregistrements et les mêmes outils. Distinguez le premier tour
des suivants et répétez la mesure. Ajoutez `--transcription` pour activer Parakeet.

[Profils matériels](installation.md#choisir-realtime1) · [Bancs de test](developpement.md) · [Rapport historique de la version 0.3.1 sur le tri des outils](https://github.com/lfpoulain/localive/blob/9d56378/docs/mesures.md)
