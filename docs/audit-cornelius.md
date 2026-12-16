# Localive pour Cornelius

## Quel modèle garder ?

**LFP E192** est le profil par défaut pour les conversations en français. Il fonctionne sur la machine testée avec les outils de Cornelius. **E128** est le choix à essayer si la mémoire vidéo manque. **E128-K6** utilise les mêmes poids avec six experts actifs par jeton au lieu de huit. La version **Fish Audio Q4_K_M** permet de comparer avec le modèle de référence. Toutes les variantes partagent le même encodeur. [Installation et mémoire](installation.md#choisir-realtime1)

Les mesures ci-dessous portent sur E192 et E128 standard. Pour comparer toutes les variantes, il faudrait rejouer un corpus plus large avec les mêmes outils et consignes, compter les appels corrects, puis comparer le délai médian et les 5 % de réponses les plus lentes, à froid et à chaud.

## Ce qui reste dans le parcours courant

| Composant | Pourquoi le garder |
|---|---|
| WebRTC et WebSocket | Le miroir utilise le premier, les satellites le second. Les deux partagent la même session vocale. |
| Silero et Smart Turn | Ils distinguent une pause dans une phrase de la fin de la demande. |
| Parakeet (facultatif) | Cornelius l’active pour transcrire les demandes quand le profil autorise la mémoire. |
| Realtime1 | Il entend la demande et reçoit les outils du client. L’anticipation de la réponse réduit l’attente quand la phrase se termine à la première pause. |
| Phonon | Il lit la réponse au fil des phrases avec les voix demandées par Cornelius. |
| SearXNG | Il démarre à la demande si un client déclare la recherche web et si elle est activée. |

Localive lance un seul serveur de conversation avec le modèle choisi et son encodeur audio. La [migration des anciens réglages](installation.md#passer-à-localive-10) conserve les poids sur disque. Le [raccrochage à la voix](protocole.md#raccrocher-à-la-voix) utilise un appel d’outil de Realtime1.

## Faut-il un deuxième modèle de décision ?

L’ancien **arbitre d’interruption** classait une voix entendue pendant la réponse. Il pouvait ignorer un aparté, corriger la demande, arrêter la réponse ou enchaîner sur un autre sujet. Localive ajoutait parfois une consigne au modèle ou demandait une précision. En mode « chacun son tour », le serveur ignore le micro pendant la réponse. L’arbitre n’aurait aucune parole à classer. Si les interruptions sont autorisées, les règles conservées baissent le volume, filtrent les copies du son joué et interrompent la sortie quand une nouvelle demande est validée. Elles ne savent pas toujours distinguer un aparté d’une nouvelle question.

Le **sélecteur d’outils** réduisait le catalogue après transcription. Realtime1 peut lancer une génération anticipée à partir de la voix et du catalogue complet. Le serveur vérifie la fin de parole et la correspondance du contexte avant d’utiliser cette génération. Seuls les appels structurés, encore proposés dans le catalogue actif, peuvent être envoyés au client. Un appel dont le schéma a changé est rejeté.

Les [mesures du dépôt](mesures.md) donnent 24 appels corrects sur 24 avec E192 et 32 sur 32 avec E128 sur quatre familles de demandes, pour 21 outils. Le tri d3-mini prenait 500 à 649 ms sur un autre appareil avec 18 outils. Les conditions diffèrent. On ne peut pas déduire un gain de latence sur la machine actuelle en soustrayant ces valeurs. Réévaluer la sélection seulement si les erreurs d’outil se multiplient sur un catalogue plus grand.

## Pourquoi conserver Parakeet ?

La transcription est utile à la mémoire de Cornelius. Le miroir n’a besoin d’aucun texte pour diffuser la réponse. Le seul signal nécessaire à l’activation est `session.localive.transcription`. Le serveur Cornelius le déduit de l’autorisation du profil et de la présence, à l’ouverture puis à chaque changement. [Contrat de session](protocole.md#transcription-facultative-pour-la-mémoire)

La génération, les appels d’outils, le raccrochage et la réouverture du micro sont indépendants de ce traitement. Localive garde la voix des tours précédents en mémoire vive pour la conversation. La synthèse lit uniquement la réponse. Au premier usage, Parakeet charge ses poids dans un thread dédié. Ils restent chargés jusqu’à l’arrêt du serveur. L’absence de Photon ou la perte d’une transcription peut laisser un souvenir incomplet.

## Réglages vérifiés pour Realtime1

La [fiche du modèle](https://huggingface.co/fishaudio/realtime1-mini-thinker) recommande une température de 0,6 pour la voix en direct. Le [serveur de référence de Fish](https://github.com/fishaudio/fish-realtime/blob/main/realtime/README.md) garde la voix des tours précédents et prépare une réponse annulable lors des pauses. Localive applique ces principes avec llama.cpp et les variantes GGUF du catalogue. Il utilise Silero et Smart Turn pour détecter les tours, puis Phonon pour la voix. Le détecteur ATD et le moteur de service de Fish ne sont pas inclus.

Sur E192, une demande d’heure suivie du calcul « sept fois six » a été rejouée avec les deux réglages de réflexion. Les deux modes ont appelé `clock__read` et trouvé 42. Sur le calcul, la génération complète a pris 242 et 251 ms en mode rapide, 721 et 725 ms avec réflexion étendue. Ces mesures excluent la synthèse, le transport vers le miroir et la lecture. Ce petit essai justifie le mode rapide par défaut pour ces demandes. Il ne mesure pas la qualité du raisonnement complexe. L’option **Réflexion étendue** se trouve dans les réglages avancés de Realtime1.

## Architecture actuelle

`live.py` pilote les sessions et les transitions entre écoute et réponse. `microphone.py` reçoit et segmente la voix. `replies.py` prépare les consignes, le contexte et les réponses anticipées. `live_tools.py` suit les appels d’outils et leurs résultats. `playback.py` cadence la synthèse, la lecture et les sous-titres. [Détails et tests](developpement.md)

## Pourquoi le micro se rouvrait

1. Une valeur `false` reçue de Cornelius pouvait annuler le réglage serveur. L’attente s’applique désormais dès que le client ou le serveur la demande. Les interruptions nécessitent que les deux l’aient désactivée.
2. Le premier son synthétisé libérait le micro. Il peut précéder un appel d’outil ou plusieurs phrases. La session attend maintenant la fin du calcul, de la synthèse, du tampon audio et des trames WebRTC en attente.
3. La détection de parole et la file d’entrée pouvaient conserver une seconde demande. Le passage en pause vide l’entrée. La transcription du tour déjà accepté continue. Les sons reçus pendant la pause sont ignorés.

Cela vaut aussi pour un accueil, une annonce ou un message d’attente. Une réponse vide ou en erreur libère le micro quand la sortie est vide. Un micro coupé par le client reste coupé. [Contrat de session](protocole.md#attendre-la-réponse-avant-de-réécouter)

## Vérifications réalisées

Avec les nouvelles versions de Cornelius et Localive, un essai du transport satellite WebSocket avec un profil fictif et une base en mémoire a chargé Parakeet à la demande. Le satellite a reçu de l’audio et la phrase du WAV de calcul est arrivée dans l’extracteur simulé. Un autre essai avec trois tours, mémoire désactivée puis activée puis désactivée, n’a transcrit que le deuxième tour.

**Mesures antérieures au découplage de Parakeet.** Deux demandes successives ont été envoyées en WebSocket avec les WAV du dépôt, Parakeet et Phonon. Le client de démonstration a déclaré trois outils avec le profil `cornelius`. Les deux variantes ont sélectionné `clock__read` pour l’heure, puis donné 42 pour le calcul sans appeler d’outil.

| Délai entre la fin estimée de parole et le premier audio prêt | LFP E192 | LFP E128 |
|---|---:|---:|
| Heure avec outil simulé, `wake_clock.wav` | 978 ms | 1 040 ms |
| Calcul, `wake_calculation.wav` | 776 ms | 619 ms |

Une seule observation par case, hors transport et haut-parleur. La version Fish Audio Q4_K_M n’a pas été testée. [Rejouer les demandes](protocole.md#essayer-avec-un-fichier-wav)

Lors du contrôle après découpage, E192 a de nouveau obtenu l’heure via l’outil et donné 42 pour le calcul. Le premier son était prêt après 947 ms puis 760 ms.

Lors d’un autre essai, le serveur imposait l’attente et le client envoyait `false`. Deux extraits de parole injectés pendant un outil puis durant la lecture ont été ignorés. La demande suivante a été transcrite et traitée. Les tests automatisés contrôlent aussi les interruptions autorisées, les erreurs, les changements en session et le tampon WebRTC.

## Priorités suivantes

1. **Limiter l’accès à l’API Live.** Sur une seule machine, garder `127.0.0.1`. À distance, configurer un jeton partagé avec Cornelius et limiter l’accès réseau aux appareils concernés. [Configuration réseau](cornelius.md#cornelius-sur-une-autre-machine)
2. **Tester le miroir et un satellite physiques.** Avec un outil lent et une réponse en plusieurs phrases, parler au milieu puis juste après la dernière syllabe. Vérifier les transcriptions et la colonne **Micro**. Si la sortie du client est encore audible à la réouverture, ajouter un accusé de fin de lecture côté client avec un délai de secours. Le serveur ignore le tampon matériel du haut-parleur.
3. **Mesurer les erreurs réelles avant d’ajouter un moteur.** Rejouer les demandes qui ont échoué sur des outils similaires, des noms d’appareils ambigus et des voix de fond. Distinguer une mauvaise transcription d’un mauvais choix d’outil et d’un retard de lecture.
