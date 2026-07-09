# SynchroVideo

Recolle la piste audio française (bonne qualité audio, mauvaise vidéo) sur la piste
vidéo anglaise (bonne vidéo, montage différent/plus court), en les resynchronisant
automatiquement. L'audio français n'est **jamais coupé** : c'est la vidéo anglaise
qui est ralentie ou figée pour rattraper le rythme de l'audio.

Comment ça marche en résumé : les deux vidéos sont comparées image par image
(empreintes perceptuelles) pour retrouver, plan par plan, ce qui correspond entre
les deux montages, puis un algorithme d'alignement de séquences détecte les
correspondances et les coupures. Voir les docstrings de `synchro_video/align.py`
pour le détail de l'algorithme.

## Prérequis

- **Python 3.11+**
- **ffmpeg / ffprobe** — doivent être sur le `PATH`, ou indiqués via `--ffmpeg-dir`
  (voir plus bas). Installation rapide sous Windows :
  ```
  winget install --id=Gyan.FFmpeg -e
  ```
  Redémarrez le terminal après l'installation pour que le `PATH` soit à jour.
- **realesrgan-ncnn-vulkan** (uniquement pour la commande `upscale`, optionnelle) —
  binaire + modèles à placer dans `tools/realesrgan-ncnn-vulkan/` (non versionné,
  ~50 Mo) :
  ```
  curl -L -o tools/realesrgan-ncnn-vulkan.zip https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip
  ```
  puis dézipper dans `tools/realesrgan-ncnn-vulkan/` (le dossier doit contenir
  directement `realesrgan-ncnn-vulkan.exe` et un sous-dossier `models/`). Nécessite
  un GPU compatible Vulkan ; sans lui, `align`/`qc`/`render`/`run`/`gui`
  fonctionnent normalement.

## Installation

Depuis la racine du dépôt :

```
python -m pip install -r requirements.txt
```

## Utilisation

Le workflow recommandé se fait en 3 étapes : `align` (rapide) → `qc` (relecture
humaine des vignettes générées) → `render` (lent, l'étape de ré-encodage). Ne
lancez `render` qu'une fois l'EDL validé visuellement, sous peine de devoir
recommencer un rendu de 20+ minutes.

### 1. Vérifier que les deux fichiers sont bien lus

```
python -m synchro_video probe --en "version-EN/episode.mp4" --fr "version-FR/episode.avi"
```

Affiche durée, résolution, framerate et codecs des deux flux.

### 2. Calculer l'alignement (EDL)

```
python -m synchro_video align \
  --en "version-EN/episode.mp4" \
  --fr "version-FR/episode.avi" \
  --out episode.edl.json
```

Produit `episode.edl.json` (et `episode.edl.csv` pour relecture rapide dans un
tableur) : la liste des segments avec, pour chacun, son type (`match` ou
`freeze`), ses bornes temporelles côté FR/EN et son facteur de vitesse. Prend
quelques secondes à ~1 minute selon la longueur de l'épisode.

La commande affiche aussi un résumé (durée totale figée, segments à ralenti
agressif signalés `⚠`) — un total figé anormalement élevé (largement plus que
l'écart de durée entre les deux fichiers) indique probablement un problème
d'alignement plutôt qu'un vrai écart de montage.

### 3. Relire le rapport QC avant de rendre

```
python -m synchro_video qc \
  --edl episode.edl.json \
  --en "version-EN/episode.mp4" \
  --fr "version-FR/episode.avi" \
  --out episode.qc
```

Génère `episode.qc/report.md` avec, pour chaque segment, une vignette FR et
une vignette EN côte à côte au même point de montage. Ouvrez ce fichier
Markdown (VS Code, ou tout visualiseur Markdown) et vérifiez que chaque paire
montre bien la même scène — c'est la seule vérification fiable avant de lancer
le rendu complet.

### 4. Rendre la vidéo finale

```
python -m synchro_video render \
  --edl episode.edl.json \
  --en "version-EN/episode.mp4" \
  --fr "version-FR/episode.avi" \
  --out episode_final.mp4
```

Ré-encode chaque segment puis mux avec l'audio FR intégral. Compter de l'ordre
de quelques minutes pour un épisode de 20-25 minutes. Le fichier de travail
intermédiaire (`episode_final.work/`) est supprimé automatiquement à la fin ;
ajoutez `--keep-work-dir` pour le conserver (utile en cas de debug).

### Raccourci : tout enchaîner

Une fois la confiance établie sur un premier épisode, `run` enchaîne les 3
étapes (l'EDL et le rapport QC sont quand même écrits sur disque, seulement
pas relus avant le rendu) :

```
python -m synchro_video run --en "version-EN/episode.mp4" --fr "version-FR/episode.avi" --out episode_final.mp4
```

### Upscale IA du fichier EN (optionnel, avant `align`)

La vidéo EN est parfois en 720p alors que la cible de livraison est du 1080p.
`upscale` produit un master EN en 1080p dont le détail est reconstruit par IA
(Real-ESRGAN, modèle anime), pas juste redimensionné — les lignes restent
nettes au lieu d'être floues :

```
python -m synchro_video upscale --in "version-EN/episode.mp4" --out "version-EN/episode_1080p.mp4"
```

Utilisez ensuite ce fichier comme `--en` pour `align`/`run` (l'alignement peut
aussi tourner directement sur le fichier basse résolution d'origine — les
timestamps sont identiques, seule la finesse de l'image change — puis vous ne
pointez `render`/`run` que sur le fichier upscalé pour le rendu final).

Compter environ 1h-1h30 pour un épisode de 20-25 minutes sur un GPU récent
(traitement image par image). L'espace disque temporaire est traité par lots
bornés (`--work-dir`, nettoyé automatiquement sauf `--keep-work-dir`) pour ne
jamais retenir tout l'épisode upscalé sur le disque en même temps.

### Interface graphique

```
python -m synchro_video gui
```

Ouvre une fenêtre (Tkinter, aucune dépendance à installer) permettant de
choisir les fichiers EN/FR et le chemin de sortie, puis de lancer l'équivalent
de `run` en un clic. Le journal de progression s'affiche dans la fenêtre.

### Segments sans correspondance EN (`--cut-gaps`)

Par défaut, un passage FR sans aucune scène EN correspondante (ex : un
interlude ou l'outro absent du montage EN) est comblé par une image EN figée
pendant que l'audio FR continue de jouer normalement (segment `freeze`) —
l'audio FR n'est jamais coupé.

Avec `--cut-gaps` (sur `render`/`run`, ou la case à cocher correspondante
dans la GUI), ces passages sont au contraire **retirés entièrement** du
rendu final (vidéo ET audio FR) plutôt que comblés :

```
python -m synchro_video run --en "..." --fr "..." --out episode_final.mp4 --cut-gaps
```

## Réglages

Les constantes par défaut (calibrées sur un épisode réel de test) sont dans
`synchro_video/config.py`, et surchageables en ligne de commande sur `align`/`run` :

- `--gap-open` / `--gap-extend` : coût d'ouverture/poursuite d'une coupure dans
  l'alignement. Si l'EDL détecte trop de petites coupures parasites, augmentez
  `--gap-open` ; si de vraies coupures ne sont pas détectées, diminuez-les.
- `--sample-fps` : fréquence d'échantillonnage pour le hashing (5 fps par
  défaut, largement suffisant pour délimiter les plans à ±0.2s près).

Les seuils de ralenti/figé (1.5x, 2.0x, plancher d'accéléré 0.5x) sont dans
`config.py` (`SOFT_STRETCH_CAP`, `HARD_STRETCH_CAP`, `SPEEDUP_FLOOR`).

## Dépannage

- **`ffmpeg/ffprobe introuvables`** : passez `--ffmpeg-dir "C:\chemin\vers\bin"`
  sur n'importe quelle commande, ou définissez la variable d'environnement
  `SYNCHRO_VIDEO_FFMPEG_DIR`.
- **`UnicodeEncodeError` dans la console** sur des noms de fichiers avec
  caractères spéciaux : lancez avec `set PYTHONIOENCODING=utf-8` avant la
  commande (PowerShell : `$env:PYTHONIOENCODING="utf-8"`).
- **Trop de segments `freeze` / résultat incohérent** : relisez d'abord
  `episode.edl.csv` ou le rapport QC — si les vignettes ne correspondent pas du
  tout, l'alignement a probablement divergé ; ajustez `--gap-open`/`--gap-extend`
  et relancez `align` (rapide, pas besoin de re-rendre).
