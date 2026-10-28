# Téléchargements manuels

> Tout ce que l'utilisateur télécharge lui-même (Claude ne le fait pas) : où le trouver, où le
> mettre, sous quelle forme. Dernière mise à jour : 28 octobre 2026.
> Rien de ce qui est dans `data/` ne va sur GitHub (dossier ignoré par git).

## 0. Avant de commencer : place sur le disque

Le 28 octobre, il ne restait que **17 Go libres**. C3VD fait environ 6,5 Go zippé, et presque autant
une fois décompressé ; la taille d'ETH3D n'a pas été vérifiée (archive « lourde »).

- Vérifier la place libre : `df -h .` (dans le dossier du projet).
- **Supprimer chaque archive (`.zip`, `.7z`) une fois décompressée et vérifiée.**
- Si ça ne suffit pas : mettre les données sur un disque externe et faire un lien
  (demander à Claude, une seule commande `ln -s`).

## 1. Récapitulatif

| Quoi | Taille | Quand | Dossier final |
|---|---|---|---|
| Calibration C3VD `cfhq190l_omnidirectional_params.zip` | petite | **maintenant** (étape 2a) | `data/raw/c3vd/calibration/` |
| Vidéo C3VD `trans_t2_a` | ~1-2 Go* | **maintenant** (étape 2a) | `data/raw/c3vd/trans_t2_a/` |
| Vidéos C3VD `desc_t4_a`, `trans_t2_c`, `trans_t3_a` | ~5 Go* en tout | avant l'étape 3 (~4 nov) | `data/raw/c3vd/<nom_vidéo>/` |
| ETH3D `multi_view_training_dslr_undistorted.7z` | non vérifiée | avant l'étape 3 (~4 nov) | `data/raw/eth3d/` |
| EndoSLAM (optionnel) | non vérifiée | étape 6, seulement s'il reste du temps | `data/raw/endoslam/` |

\* Estimation : les 4 vidéos font ~6,5 Go en tout d'après la page C3VD ; la taille de chacune n'a pas été vérifiée.

## 2. C3VD (coloscopie, fantôme en silicone)

- **Page :** https://durr.jhu.edu/C3VD (les fichiers sont des liens Google Drive).
- **Licence :** CC BY-NC-SA 4.0, citer l'article C3VD dans le rapport.
- **Comment :** dans le navigateur, cliquer sur le lien de chaque fichier puis « Télécharger ».
  Pour les gros fichiers, Google Drive affiche un avertissement « impossible d'analyser les virus » :
  cliquer « Télécharger quand même ».
- **Décompresser** (exemple pour `trans_t2_a`, depuis le dossier du projet) :
  ```bash
  mkdir -p data/raw/c3vd
  unzip ~/Téléchargements/trans_t2_a.zip -d data/raw/c3vd/
  unzip ~/Téléchargements/cfhq190l_omnidirectional_params.zip -d data/raw/c3vd/calibration/
  ```
  (le dossier de téléchargement peut s'appeler `~/Downloads` selon la langue du système)

### Format attendu après décompression

```text
data/raw/c3vd/
├── calibration/
│   └── ... fichier(s) de paramètres omnidirectionnels (format à inspecter à l'étape 2a)
├── trans_t2_a/
│   ├── 0000_color.png, 0001_color.png, ...   images couleur  ← les seules utilisées
│   ├── ... profondeur, normales, flux, occlusion (non utilisés, on les laisse)
│   └── pose.txt                                une pose 4x4 par image (caméra -> monde)
├── desc_t4_a/      (même structure)
├── trans_t2_c/     (même structure)
└── trans_t3_a/     (même structure)
```

Les noms exacts des images (`0000_color.png` ci-dessus) **ne sont pas vérifiés** : c'est un exemple.
L'important : un dossier par vidéo, portant le nom de la vidéo, contenant les images couleur et `pose.txt`.

- Si le zip crée un dossier en trop (`trans_t2_a/trans_t2_a/`), ce n'est pas grave : le signaler à Claude.
- **Ne rien trier, renommer ni supprimer** à l'intérieur : Claude inspecte d'abord (étape 2a).
- Contrôle rapide : `ls data/raw/c3vd/trans_t2_a | head` et `wc -l data/raw/c3vd/trans_t2_a/pose.txt`
  (doit être proche du nombre d'images couleur : 194 pour `trans_t2_a`).

## 3. ETH3D (images naturelles, appareil photo reflex)

- **Lien direct :** https://www.eth3d.net/data/multi_view_training_dslr_undistorted.7z
- **Licence :** CC BY-NC-SA 4.0.
- **Comment :** en ligne de commande, ce qui permet de reprendre si la connexion coupe :
  ```bash
  cd ~/Téléchargements
  wget -c https://www.eth3d.net/data/multi_view_training_dslr_undistorted.7z
  ```
  (si coupure : relancer exactement la même commande, `-c` reprend où ça s'était arrêté)
- **Si `ERR_EMPTY_RESPONSE` ou échec :** essayer sans VPN ou sur un autre réseau (ex. partage
  de connexion du téléphone, Wi-Fi de l'université) ; essayer `eth3d.net` sans `www` ; regarder
  sur la page « Datasets » du site s'il existe un téléchargement scène par scène.
- **Décompresser** (7z est déjà installé) :
  ```bash
  7z x ~/Téléchargements/multi_view_training_dslr_undistorted.7z -o data/raw/eth3d/
  ```

### Format attendu après décompression

```text
data/raw/eth3d/
├── courtyard/
│   ├── images/dslr_images_undistorted/*.JPG      images (très grandes, réduites par le code)
│   └── dslr_calibration_undistorted/
│       ├── cameras.txt                            K de chaque caméra (format COLMAP)
│       ├── images.txt                             poses monde -> caméra (quaternion + t)
│       └── points3D.txt                           points 3D (servent au test de reprojection)
├── delivery_area/   (même structure)
└── ... 13 scènes en tout
```

Les noms de sous-dossiers ci-dessus **ne sont pas vérifiés** ; l'important est d'avoir un dossier
par scène directement dans `data/raw/eth3d/` (pas `data/raw/eth3d/multi_view_.../courtyard/`).

- **Plan B** si ETH3D reste inaccessible : MegaDepth-1500 (en parler à Claude d'abord, ce n'est pas
  le même format et il faut signaler un biais dans le rapport).

## 4. EndoSLAM (optionnel, tissu réel ex vivo) — ne pas télécharger maintenant

- **Données :** https://data.mendeley.com/datasets/cd2rtzm23r ; code : https://github.com/CapsuleEndoscope/EndoSLAM
- **Non vérifié :** taille, format des poses, calibration, licence. À regarder avec Claude à
  l'étape 6, seulement s'il reste du temps et de la place.
- Dossier prévu : `data/raw/endoslam/`.

## 5. Ce qu'il ne faut PAS télécharger à la main

- **Poids des réseaux** (SuperPoint/LightGlue, LoFTR, RoMa) : téléchargés automatiquement au
  premier lancement (étape 4b), dans `~/.cache/`, quelques centaines de Mo en tout.
- **Pilote NVIDIA** : déjà installé (595.99), GPU détecté.

## 6. Règles

- Une fois en place, **personne ne modifie `data/raw/`** : le code lit seulement ; les images
  corrigées ou réduites iront dans `data/processed/`.
- Supprimer les archives après décompression est la seule suppression prévue, et c'est
  l'utilisateur qui la fait.
- Après chaque téléchargement, le dire à Claude en début de session pour qu'il vérifie le contenu.
