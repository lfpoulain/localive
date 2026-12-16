# Brancher Cornelius

Localive implémente l'API Live d'OpenAI (`/v1/live/sessions`) : pour Cornelius, c'est un
serveur Live comme un autre. Aucun module ni correctif n'est nécessaire.

## En trois étapes

1. Dans Cornelius : **Administration → Mise en route → Voix de Cornelius**, fournisseur de la
   conversation **OpenAI**.
2. Dans **Serveur Live**, collez l'adresse de Localive. L'administration de Localive l'affiche
   dans **Accueil** et **Cornelius**. Utilisez `http://127.0.0.1:8787/v1` si les
   deux tournent sur la même machine.
3. Cornelius envoie la valeur de **Clé OpenAI** (`OPENAI_API_KEY`) à Localive.
   Pour une installation entièrement locale, utilisez un jeton dédié à Localive.
   Si d’autres fonctions de Cornelius utilisent cette clé, vérifiez leur configuration
   avant de la remplacer.

Le réglage s'applique à la conversation suivante. Elle apparaît sur l'accueil de
l'administration de Localive.

Équivalent dans le `.env` de Cornelius : `CORNELIUS_LIVE_BASE_URL=http://127.0.0.1:8787/v1`
(la valeur saisie dans l'administration de Cornelius est prioritaire).

## Cornelius sur une autre machine

Dans l'administration de Localive, **Serveur** :

1. **Adresse d'écoute** : `0.0.0.0` (tout le réseau local).
2. Choisissez un **jeton d’accès** dédié et mettez **la même valeur** dans `OPENAI_API_KEY`
   chez Cornelius. En HTTP, celui-ci circule en clair. Évitez de transmettre une clé
   de service externe sur cette connexion.
3. Redémarrez Localive (bouton en haut de l'administration).

Dans Cornelius, utilisez alors l'adresse réseau affichée par Localive, par exemple
`http://192.168.1.50:8787/v1`. Le pare-feu de la machine Localive doit autoriser le port 8787
(TCP) et, pour le miroir en WebRTC, les ports UDP éphémères.

## Qui se connecte comment

| Client | Transport | Audio |
|---|---|---|
| Miroir (navigateur) | WebRTC : offre SDP via le serveur Cornelius, puis WebSocket de contrôle `…/attach` | Opus, directement entre le navigateur et Localive |
| Satellites | WebSocket `/v1/live/sessions` | PCM 16 kHz relayé par Cornelius |
| Autres clients Live | WebSocket ou WebRTC | Idem |

Le miroir échange son audio **directement** avec Localive : sur le réseau local, le navigateur
doit pouvoir joindre la machine Localive. Aucun serveur STUN extérieur n'est contacté.

## Ce qui change pour Cornelius

- La conversation, la transcription et la voix sont locales.
- Les outils de Cornelius (heure, météo, bus, maison, mémoire, cartes, agents) fonctionnent
  comme avec OpenAI : Localive les appelle et attend leur résultat.
- La recherche web (module Web de Cornelius) passe par SearXNG, sur la machine Localive.
- Le modèle de délégation choisi dans Cornelius est ignoré : Localive répond avec le
  profil choisi dans **Realtime1**.
- Les voix GPT-Live (Cedar, Marin…) deviennent la voix masculine ou féminine de Localive.

## Mémoire de Cornelius

L’activation automatique nécessite une version de Cornelius qui envoie [`session.localive.transcription`](protocole.md#transcription-facultative-pour-la-mémoire). Activez la mémoire dans le profil Cornelius et configurez le fournisseur d’extraction. Laissez **Transcrire les demandes avec Parakeet** désactivé dans Localive si les autres clients n’ont pas besoin de texte. Un client qui ne transmet pas ce signal conserve la valeur par défaut du serveur.

Cornelius demande la transcription quand la personne est seule, reconnue et autorisée. Un satellite utilise le profil qui lui est associé. Une reconnaissance en cours de conversation peut activer Parakeet. La perte d’autorisation arrête les nouvelles transcriptions et écarte les résultats en attente. Seul un booléen est nécessaire pour ce signal. Cornelius garde les contrôles d’identité et d’attribution des paroles.

L’accueil de Localive affiche l’état de **Parakeet** par session. Le premier chargement peut prendre du temps. Realtime1 reçoit toujours la voix directement. Pour un allumage ou une extinction, Localive peut attendre jusqu’à 600 ms de plus pour vérifier le sens de la demande si Parakeet est déjà actif. Une demande encore en attente à la clôture peut manquer aux souvenirs. Le texte retenu est ensuite traité par le fournisseur d’extraction choisi dans Cornelius, qui peut être distant.

## Débogage temporaire

Dans Cornelius, un administrateur peut activer le **débogage complet** dans le
**Journal** avant une conversation. Cornelius demande alors les mesures de temps
et la transcription locale des demandes, même sans souvenir activé. Cette capture
ne donne aucun droit d’écriture dans la mémoire du profil. Parakeet peut être
indisponible ou terminer trop tard. Le texte transcrit peut différer de ce que
Realtime1 a compris directement dans l’audio.

Les traces détaillées restent en mémoire dans Cornelius pendant 15 minutes au
maximum. Tout export enregistre une copie qui peut contenir des données privées.

## Réponses factuelles

Pour une date de naissance ou de décès publique, le modèle peut vérifier la réponse
avec la recherche Web déjà autorisée par Cornelius. Si la date annoncée ne figure pas
dans les extraits obtenus, Localive indique qu’il ne peut pas la vérifier. Quand le
Web est désactivé, cette vérification reste indisponible. Une carte déjà affichée ne
déclenche pas de seconde réponse si la première a été prononcée.

## Micro et interruptions

Dans Cornelius, ouvrez **Modèle de conversation**. Si votre miroir est seul en conversation,
sa case **Attendre la réponse avant de réécouter** décide à la prochaine ouverture.
Décochez-la pour interrompre Cornelius à la voix. Localive baisse le volume puis attend
environ une demi-seconde de silence pour valider la nouvelle demande. Sur un « stop » isolé
reconnu à temps par Parakeet, il garde le silence. Une question après « stop » reste traitée.

Si Parakeet est déjà actif, un ordre d’allumage ou d’extinction qui contredit la
transcription est bloqué avant son envoi. Un contrôle qui tarde trop bloque aussi cet
envoi. Sans transcription, seul le modèle vocal interprète la demande. Les commandes de
groupe nécessitent une version de Cornelius qui accepte plusieurs cibles. Le bilan se
fonde sur les états confirmés individuellement par Home Assistant.

Dès qu’une autre conversation démarre sur le même serveur, l’option **Attendre la fin
de la réponse avant de réécouter** de Localive, dans **Conversation**, peut imposer la
pause à tous les clients. Si elle est décochée, chacun conserve son choix. Dès qu’une
seule conversation reste ouverte, le choix du miroir reprend la main. Un miroir au
repos ne compte pas. Mettez les deux applications à jour pour bénéficier de cette règle.

La colonne **Micro** de l’accueil indique « En pause », « Ouvert » ou « Coupé par le client ».
Sur le miroir, « Écoute en pause » puis « À l’écoute » sous l’orbe indiquent quand parler.

## Dépannage

| Symptôme | Piste |
|---|---|
| « Connexion trop longue » dans Cornelius | Localive démarre encore (accueil de l'administration), ou l'adresse est fausse |
| « Erreur Live » dès l'ouverture | Journal de Localive : jeton refusé, format audio, cerveau indisponible |
| Le miroir ne s'entend pas, les satellites oui | WebRTC bloqué : pare-feu UDP de la machine Localive, ou navigateur sur un autre réseau |
| Il ne cherche pas sur le web | Accueil de l'administration → Recherche web : Docker absent ou arrêté |
| Il n'entend pas une phrase | Vérifiez la colonne Micro, puis la sensibilité dans Conversation → Réglages avancés |
| La première réponse est lente | Le cerveau lit les longues consignes de Cornelius (plusieurs secondes la première fois, puis en cache) |
