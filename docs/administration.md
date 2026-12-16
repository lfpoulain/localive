# Administration de Localive

Ouvrez [l’administration locale](http://127.0.0.1:8787). L’accueil indique le modèle réellement en service, le mode d’écoute et l’adresse à coller dans le champ **Serveur Live** de Cornelius.

## Pendant une conversation

La carte **Micro** indique si Cornelius décide pour une conversation seule ou si la règle commune s’applique. La table des sessions affiche le transport et l’état du micro. **En pause** signifie que Localive ignore les sons pendant le tour de Cornelius. **Coupé par le client** reste prioritaire, même lorsque le tour se termine. **Premier son prêt** mesure le délai de la dernière réponse entre la fin de parole estimée et le premier audio synthétisé, hors transport et haut-parleur.

La colonne **Parakeet** indique si la transcription est désactivée, en chargement, active ou indisponible pour cette session. Une erreur de transcription laisse la conversation vocale fonctionner.

## Réglages

| Page | Usage |
|---|---|
| Conversation | Attendre la fin de la réponse, choisir les voix, parler pendant une attente ou raccrocher sur une formule de fin |
| Realtime1 | Installer et choisir LFP E192, LFP Light E128, LFP Light E128-K6 ou Fish Audio Q4_K_M |
| Serveur | Régler l’adresse, le port, le jeton et la recherche web |

Les paramètres moins fréquents restent dans **Réglages avancés**. [Liste et valeurs par défaut](reglages.md)

**Enregistrer** applique les changements et écrit `localive.toml`. Une bannière indique ceux qui attendent un redémarrage. Le bouton **Redémarrer Localive** nécessite le lanceur ou le service Linux. Attendez la fin des conversations et des téléchargements.

## Diagnostic

**Journal** affiche les étapes du démarrage, les délais de réponse et les noms des outils. Le fichier local est `.runtime/logs/localive.log`. Le mode `python -m localive -v` peut inclure des données de conversation. Évitez de diffuser le journal brut.

Si Localive n’est pas prêt, vérifiez l’accès à Phonon puis les fichiers de Realtime1. L’accueil prévient également si le moteur s’arrête ou si l’accès réseau est ouvert sans jeton. [Connexion du miroir](cornelius.md)
