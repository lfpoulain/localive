# Fonctionnement

Cornelius envoie la voix sur WebRTC ou WebSocket. Localive utilise un seul modèle de conversation, **Realtime1-Mini-Thinker**. Il appelle les outils du client et produit du texte. Phonon transforme ce texte en audio français.

## Tours de parole

Lorsque l’historique atteint sa limite, Localive prépare la prochaine fenêtre de
contexte pendant la lecture de la réponse. Cette préparation est réservée au
moteur local et cède la place à toute nouvelle demande. Elle ne modifie ni la
limite de l’historique ni les outils exécutés.

Si une phrase semble inachevée, Localive peut commencer le calcul en silence
pendant l’hésitation. Il attend toujours la validation du tour avant de parler
ou d’exécuter un outil. Si la personne reprend la parole, le calcul est écarté.

Silero détecte la parole. Après une pause de 200 ms, Smart Turn évalue l’intonation pendant que Realtime1 peut anticiper la réponse. Si la personne reprend la parole, la vérification est annulée. Une phrase inachevée peut rester ouverte jusqu’à 3 s. Le modèle reçoit alors une consigne pour demander la suite.

## Écoute directe de la voix

Chaque demande vocale entre dans le contexte de Realtime1 sous forme de WAV mono à 16 kHz. Les tours précédents conservent leur audio pendant la session, dans les limites du nombre de tours et du contexte. Le budget utilise les 13 jetons par bloc d’une seconde indiqués dans la [fiche de Fish Audio](https://huggingface.co/fishaudio/realtime1-mini-thinker). Les réponses conservent les paroles et les appels d’outils. La réflexion privée reste hors de l’historique et de la synthèse.

Localive peut lancer la génération dès la vérification de fin de phrase. Seul un tour validé avec le même contexte et les mêmes outils peut utiliser le résultat. Une reprise de parole annule le brouillon. Aucune action du brouillon ne part avant cette validation.

La transcription pour la [mémoire de Cornelius](cornelius.md#mémoire-de-cornelius) s’exécute dans un traitement séparé après validation du tour. Une file bornée garde l’ordre des demandes. Realtime1 travaille directement sur la voix. Si Parakeet est actif, Localive utilise aussi son résultat pour vérifier un ordre domotique et pour distinguer un « stop » isolé d’une nouvelle demande. [Fonctionnement avec Cornelius](cornelius.md#micro-et-interruptions)

Les [variantes de Realtime1](installation.md#choisir-realtime1) utilisent un encodeur audio partagé et llama.cpp b13331. Au lancement, Localive vérifie la présence des fichiers et la capacité audio annoncée par le moteur. Une installation incomplète reste accessible dans l’administration.

## Interruptions

Le mode [Attendre la fin de la réponse](protocole.md#attendre-la-réponse-avant-de-réécouter) ignore le micro pendant tout le tour. Le serveur attend la fin de la génération, de la synthèse, du tampon de sortie et des trames WebRTC encore en attente. L’audio ignoré ne peut pas constituer le début de la demande suivante.

Quand les interruptions sont autorisées, la voix baisse dès qu’une personne parle. Une nouvelle prise de parole validée coupe la réponse et transmet la voix directement à Realtime1. Une comparaison avec l’audio joué écarte les copies proches. Activez l’annulation d’écho si le micro capte beaucoup le haut-parleur. Un aparté peut encore être pris pour une nouvelle demande.

## Sélection des outils

Realtime1 reçoit directement les outils déclarés par Cornelius. Localive vérifie qu’un appel figure toujours dans le catalogue actif. Un résultat validé peut fournir un résumé que Phonon lit directement. Sinon, le modèle poursuit avec le résultat de l’outil. Le délai par défaut d’un outil est de 60 s.

## Cache et latence

Les consignes de Cornelius et ses outils peuvent occuper plusieurs milliers de jetons. llama.cpp les garde en cache
d'une réponse à l'autre, à condition qu'elles ne changent pas : l'heure à la minute et les
observations de la caméra accompagnent donc chaque réponse au lieu d'être dans les consignes, et
les consignes ajoutées en cours de conversation viennent après la partie stable. Les tours les
plus anciens sont retirés pour tenir dans le contexte du modèle, et chaque résultat d'outil est
limité à 6 000 caractères.

## Voix et audio

- Phonon synthétise phrase par phrase, au plus une phrase d'avance quand il reste moins de 1,2 s
  d'audio à jouer ; le moteur est libéré entre les phrases pour les autres sessions.
- Les blancs ajoutés par Phonon (environ 800 ms entre deux phrases) sont ramenés à environ 120 ms ;
  les pauses aux virgules sont gardées.
- La sortie est cadencée en temps réel (blocs de 40 ms, 120 ms d'avance) ; un retard ne déclenche
  jamais de rafale de vieux audio.
- **Annulation d'écho côté serveur (option)** : WebRTC AEC3 retire du micro la voix que Localive
  envoie. Cette option est désactivée par défaut. Le filtre textuel de Parakeet, quand il
  est actif, écarte les échos avant la vérification des commandes et l’envoi à la mémoire.

## Recherche web

La première session qui déclare l’outil hébergé `{"type":"web_search"}` dans
`session.start` ou `session.update` déclenche la préparation de SearXNG en arrière-plan.
Toutes les sessions partagent cette préparation. Le bouton **Préparer maintenant**
de l’administration permet de l’anticiper.

Par défaut, Localive vérifie Docker, prépare `.runtime/searxng/settings.yml`, crée ou
relance le conteneur local et attend une réponse JSON. Sous Windows, le réglage
`search.start_docker` autorise le lancement de Docker Desktop. Pour utiliser votre
propre instance SearXNG, définissez `search.managed = false` et renseignez `search.url`.
Avec `search.engine = "off"`, la recherche hébergée est désactivée.

Chaque appel dispose de `search.timeout_s` (6 s par défaut) pour attendre la disponibilité
du service et obtenir les résultats. Si ce délai expire, la préparation continue et la
session reçoit un avertissement `web_search_failed`. Lors d’une recherche réussie, le
client reçoit les événements `web_search_call` et les sources en `url_citation`.
