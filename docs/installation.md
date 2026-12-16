# Installation

Localive s'installe dans son dossier : un environnement Python (`.venv`), le moteur llama.cpp et
les modèles (`models/`, `.runtime/`). Rien n'est installé ailleurs, sauf l'outil `uv` et, pour la
recherche web, Docker.

## Ce que l'installeur télécharge

| Élément | Taille | Vérification |
|---|---|---|
| llama.cpp b13331 (CPU ou Vulkan sous Windows et Linux, CUDA aussi sous Linux) | 24 à 242 Mo | SHA-256 de la publication GitHub |
| Realtime1 français E192 avec encodeur | 11 Go | SHA-256 publié par Hugging Face |
| Smart Turn v3.2 (fin de tour) | 33 Mo | SHA-256 publié par Hugging Face |
| Phonon 40m-fr avec `ptts` 0.9 et les voix Ninon et Lucien | Environ 75 Mo de poids Q8 | Cache Hugging Face |
| Parakeet Ultra, facultatif, à la première demande de transcription | Environ 1,3 Go | Cache Hugging Face |
| PyTorch pour Parakeet | Taille variable selon CPU ou CUDA | Index officiel PyTorch pour le paquet CPU |

Une installation interrompue reprend où elle s'était arrêtée ; relancer l'installeur ne
retélécharge rien de ce qui est déjà vérifié.

Sur Windows et Linux x86-64, une nouvelle installation avec transcription sur CPU prend
PyTorch sur son index CPU. Cela évite de télécharger les bibliothèques CUDA de PyTorch
sur le HX 470. Les scripts standard installent les dépendances facultatives `.[asr]` afin que Cornelius puisse activer la transcription automatiquement. L’installeur
conserve une version compatible de PyTorch déjà présente. [Index PyTorch CPU](https://download.pytorch.org/whl/cpu/torch/)

Une installation Python minimale avec `pip install -e .` peut omettre Photon. Pour ajouter la transcription plus tard, exécutez `pip install -e ".[asr]"` dans le même environnement puis redémarrez. Une fois chargé, le modèle reste disponible en mémoire jusqu’à l’arrêt du serveur. Localive ne lui confie du son que pour les sessions qui le demandent.

## Avant de commencer : la voix Phonon

Phonon est un modèle « à conditions » : il faut les accepter une fois.

1. Créez un compte gratuit sur [huggingface.co](https://huggingface.co).
2. Ouvrez [huggingface.co/gradium/phonon-40m-fr](https://huggingface.co/gradium/phonon-40m-fr) et acceptez les conditions.
3. Pendant l'installation, connectez votre compte : `.venv\Scripts\hf.exe auth login` (Windows) ou
   `.venv/bin/hf auth login` (Linux). Vous pouvez aussi définir la variable `HF_TOKEN`, ou coller un
   jeton dans l'administration (Serveur → Réglages avancés → Jeton Hugging Face).

Pas encore prêt ? Installez avec `-SkipVoice` (Windows) ou `--skip-voice` (Linux), puis relancez
l'installeur plus tard.

## Windows

```powershell
winget install --id=astral-sh.uv -e        # puis rouvrir PowerShell
git clone https://github.com/lfpoulain/localive.git
cd localive
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

L’option `-Device cpu|cuda` choisit le processeur de transcription. Le réglage automatique
utilise une carte NVIDIA disponible. L’option `-Llama cpu|vulkan` choisit le moteur du modèle
conversationnel. Pour installer Localive sur une machine sans carte graphique, utilisez
`scripts/setup.ps1 -Device cpu -Llama cpu`. L’option `-SkipVoice` reporte Phonon et
`-Models realtime1-fr-light` installe la version française légère. Pour essayer E128-K6,
utilisez `-Models realtime1-fr-light-k6`.

À la première installation, le cerveau utilise par défaut llama.cpp **Vulkan**, compatible avec les cartes graphiques
récentes (NVIDIA, AMD, Intel). Pour la recherche web, installez
[Docker Desktop](https://www.docker.com/products/docker-desktop/). La première session qui
annonce l’outil hébergé `web_search` déclenche la préparation de SearXNG en arrière-plan.
Le bouton **Préparer maintenant** de l’administration permet de l’anticiper.

Lancer : double-clic sur **`Lancer Localive.cmd`**, ou
`powershell -ExecutionPolicy Bypass -File scripts/start.ps1`.

> [!NOTE]
> Docker Desktop ne donne pas accès aux cartes AMD et Intel depuis un conteneur sous Windows :
> c'est pourquoi Localive tourne directement sous Windows, et seul SearXNG est dans Docker.

## Linux

Prérequis : `uv`, et pour Vulkan le chargeur et le pilote de la carte
(Debian/Ubuntu : `sudo apt install libvulkan1 mesa-vulkan-drivers`, ou le pilote NVIDIA).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/lfpoulain/localive.git
cd localive
scripts/install-linux.sh --systemd
```

Options :

| Option | Effet |
|---|---|
| `--llama vulkan\|cuda\|cpu` | Moteur du cerveau. Par défaut Vulkan ; CUDA si une carte NVIDIA est là sans Vulkan |
| `--device cpu\|cuda` | Processeur de la transcription |
| `--systemd` | Installe et démarre le service utilisateur `localive` |
| `--skip-voice` | Reporte Phonon |
| `--models realtime1-fr-light` | Version française légère |
| `--models realtime1-fr-light-k6` | Version française légère avec six experts actifs par jeton |

Avec `--systemd` : `systemctl --user status localive`, `journalctl --user -u localive -f`.
Pour qu'il démarre sans session ouverte : `sudo loginctl enable-linger $USER`.
Sans service : `scripts/start.sh`.

## Choisir Realtime1

| Identifiant | Variante | Disque, encodeur inclus | Mémoire vidéo indicative |
|---|---|---:|---:|
| `realtime1-fr` | LFP E192, par défaut | 11 Go | 12,8 Go |
| `realtime1-fr-light` | LFP Light E128, huit experts actifs | 8,2 Go | 9,6 Go |
| `realtime1-fr-light-k6` | LFP Light E128-K6, six experts actifs | 8,2 Go | 9,9 Go |
| `realtime1-mini-thinker` | Fish Audio Q4_K_M | 21,3 Go | 21 Go |

Le sélecteur **Realtime1** propose uniquement les variantes dont les poids, l’encodeur et le moteur sont présents. Elles partagent un encodeur de 0,7 Go dans `models/Realtime1-Mini-Thinker`. L’accueil confirme l’écoute directe après démarrage. En cas de fichier manquant, complétez le téléchargement dans **Realtime1**.

Pour tester **E128-K6**, choisissez **LFP · Français Light E128-K6** dans **Realtime1 → Modèle actif**. Cliquez sur **Enregistrer** puis **Redémarrer Localive**. Le fichier GGUF active directement six experts sur 128 par jeton. Il occupe 7,5 Go supplémentaires si l’E128 standard est déjà installé. Les deux fichiers peuvent cohabiter.

Pour une première installation, passez l’identifiant à `-Models` sous Windows ou `--models` sous Linux. Pour plusieurs versions, séparez les identifiants par des virgules ou utilisez `all`. La première devient active. L’installateur respecte un fichier `localive.toml` existant et reprend par défaut le profil Realtime1 qui y figure.

Localive lance uniquement Realtime1 en local. Au chargement, un ancien modèle hors catalogue est remplacé en mémoire par le profil E192. Les anciennes adresses, clés de fournisseurs, options libres de llama.cpp et sections de décision sont ignorées. Le prochain enregistrement dans l’administration retire ces paramètres du TOML. Les poids déjà téléchargés restent sur disque. Si E192 manque, l’administration permet de télécharger ou de sélectionner une autre variante installée.

### Changer le port ou l’image de SearXNG

Chaque conteneur géré par Localive utilise le port publié et l’image choisis lors de sa
création. À la préparation de la recherche, Localive vérifie son dossier de configuration, son image et son
port. Il reconnaît également les conteneurs des anciennes versions grâce au montage de
`.runtime/searxng`.

Si l’administration indique un conflit, réglez `search.container` dans le fichier TOML et choisissez dans **Serveur → Réglages avancés** une adresse locale avec un port disponible, par exemple
`http://127.0.0.1:8889`, puis redémarrez Localive. Il crée le nouveau conteneur avec
l’image demandée. L’ancien reste disponible dans Docker. Pour confier la gestion du conteneur
à un autre service, désactivez **Gérer SearXNG dans Docker** et indiquez son adresse.

Si le serveur répond mais refuse le format JSON, ajoutez `json` aux formats de recherche
dans le fichier `settings.yml` de cette instance SearXNG, redémarrez son conteneur puis
cliquez sur **Réessayer**.

> [!WARNING]
> L'installation Linux est écrite et vérifiée syntaxiquement, mais n'a pas encore été essayée sur
> une vraie machine Linux. Les retours sont bienvenus.

## Passer à Localive 1.0

Arrêtez Localive avant la mise à jour. Sous Linux, si vous utilisez le service, exécutez
`systemctl --user stop localive`. Conservez une copie privée de `localive.toml` hors du dépôt.
Le fichier peut contenir des jetons. Les anciens modèles restent sur disque.

Depuis la branche `main`, récupérez les sources puis relancez l’installeur. Il vérifie
llama.cpp b13331, le modèle Realtime1 et son encodeur. Si votre ancien modèle ne fait
pas partie du [catalogue](#choisir-realtime1), Localive sélectionne E192. Pour une machine
plus limitée, ajoutez `-Models realtime1-fr-light` ou `--models realtime1-fr-light`,
puis sélectionnez **LFP Light E128** dans **Realtime1**.

**Avant de repasser hors ligne**, prévoyez un premier démarrage connecté avec l’accès
Hugging Face configuré. Phonon 0.9 utilise une nouvelle révision du catalogue des voix,
même si les poids français sont déjà présents. Si `huggingface.offline` est actif,
désactivez-le le temps de préparer les voix et, si nécessaire, d’ouvrir une session
avec transcription. Rétablissez ensuite le mode hors ligne et redémarrez.

### Mise à jour sous Windows

```powershell
git pull --ff-only
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
.venv\Scripts\python.exe -m localive --version
```

### Mise à jour sous Linux

```bash
git pull --ff-only
scripts/install-linux.sh
.venv/bin/python -m localive --version
```

### Vérifier la mise à jour

1. La commande de version doit afficher `1.0.0` pour cette publication. Démarrez Localive
   avec **Lancer Localive.cmd**, `scripts/start.sh` ou `systemctl --user start localive`.
2. Vérifiez le modèle et les voix dans l’administration. Le premier enregistrement des
   réglages retire les anciennes sections de décision et les paramètres des moteurs retirés.
3. Envoyez le [WAV de démonstration](protocole.md#essayer-avec-un-fichier-wav) et contrôlez
   la réponse. Pour les profils avec mémoire, vérifiez aussi la colonne **Parakeet**
   pendant une session avec [Cornelius à jour](cornelius.md#mémoire-de-cornelius).

## Mettre à jour

Pour les versions suivantes, arrêtez le serveur, exécutez `git pull --ff-only` et relancez
l’installeur de votre système avant de redémarrer. Les réglages locaux restent dans
`localive.toml`, qui est ignoré par Git.

## Désinstaller

Arrêtez Localive, supprimez son dossier, et si vous le souhaitez le conteneur SearXNG :
`docker rm -f localive-searxng`. Sous Linux avec le service :
`systemctl --user disable --now localive` puis supprimez `~/.config/systemd/user/localive.service`.
