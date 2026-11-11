# NOTES — journal du projet

> Mis à jour à la fin de chaque session : fait / reste / décisions / problèmes ouverts.

## Fait
- 28 oct 2026 (étape 0) : dépôt git initialisé à la racine `Project/` ; arborescence de la
  section 3 créée (fichiers vides avec docstring) ; `CLAUDE.md`, `.gitignore`,
  `environment.yml`, `pyproject.toml`, `configs/default.yaml`, `scripts/00_check_env.py`.
- Environnement conda `posebench` créé : Python 3.11.18, PyTorch 2.14.1+cu130, opencv 5.0.0,
  kornia 0.9.0, lightglue et romatch importés.
- 28 oct 2026 (session 2) : pilote NVIDIA 595.99 installé ; `00_check_env.py` voit le GPU
  (RTX 4060 Laptop, 7,6 Go) -> « Tout est prêt ».
- 28 oct 2026 (étape 1) : `config.py` (lecture du YAML), `geometry.py`, `estimate.py`,
  `metrics.py` + tests (`tests/test_geometry.py`, `test_metrics.py`, `test_synthetic_pipeline.py`).
  **18 tests pytest passent.** Résultats du test synthétique (500 points, K f=800) :
  sans bruit, erreurs R et t ≈ 1e-5° ; avec 1 px de bruit + 30 % de faux matches, ≈ 1,0° (R et t).
  RANSAC reproductible d'un lancement à l'autre (même résultat dans deux processus).
- Liste des téléchargements manuels donnée à l'utilisateur (C3VD, ETH3D, EndoSLAM optionnel).
- 28 oct 2026 (session 3) : installation éditable de `posebench` refaite (le projet a été déplacé de
  `~/Documents/` vers `~/code/`, pytest ne trouvait plus le paquet) -> 18 tests passent.
- 28 oct 2026 (étape 2a, plan validé) : inspection de C3VD `trans_t2_a` + calibration. Résultats :
  - Fichiers : 194 `NNNN_color.png` (1350 x 1080, RGB 8 bits, ~7 % de pixels noirs = coins masqués),
    + depth/normals/flow/occlusion (inutilisés), `pose.txt`, `coverage_mesh.obj`. Rangés dans
    `data/raw/c3vd/trans_t2_a/` et `data/raw/c3vd/calibration/`.
  - `pose.txt` : 194 lignes x 16 valeurs (virgules) = matrice 4x4 **colonne par colonne**
    (positions 4, 8, 12 = 0, position 16 = 1 ; README officiel : « column-major »). Rotations valides.
    Unités probables : mm. Caméra vers monde probable (la caméra recule le long de son axe z).
  - Mouvement : images 0-4 quasi immobiles, **5-67 vrai mouvement** (0,2 à 1,8 mm/image),
    **68-193 à l'arrêt** (~0,02 mm/image, images identiques au bruit près). Rotations faibles
    (max 1,3° à k=5, 6° à k=30).
  - Calibration (`cfhq190l_omnidirectional_values.txt`, ordre `width height cx cy a0 a2 a3 a4 e f g`) :
    modèle de **Scaramuzza** (forme MATLAB). Rayon d'un pixel : (u', v') = inv([[e, g], [f, 1]]) @
    (u - cx, v - cy), ρ = |(u', v')|, rayon = (u', v', a0 + a2ρ² + a3ρ³ + a4ρ⁴). Angle croissant avec ρ
    sur toute l'image. Demi-champ : 45° (haut/bas), 62° (gauche/droite). Focale au centre ≈ a0 = 769 px.
  - Dépôt `DurrLab/C3VD` : C++/CUDA de rendu, pas de correction de distorsion ; `render/Render.cu`
    (`pixel2Ray`) confirme le modèle et l'axe +z ; `utils/exampleDataLoader.py` : profondeur =
    valeur / 65535 x 100 mm. Lu via des résumés d'outil web, pas ligne par ligne.
- 28 oct 2026 (étape 2b) : `datasets/c3vd.py`, `datasets/c3vd_undistort.py`, `tests/test_c3vd.py`
  (8 tests ; **26 tests passent**), `scripts/01b_undistort_c3vd.py` (194 images corrigées de
  `trans_t2_a` dans `data/processed/c3vd/`, 255 Mo), `scripts/checks/c3vd_check.py` (figures dans
  `results/figures/checks/`, non versionnées).
  - Code de rendu officiel lu en entier (`Intrinsics.h`, `Render.cu`, `RenderingModule.cpp`) :
    pose.txt = matrice B1 écrite colonne par colonne, utilisée pour lancer les rayons depuis la
    caméra -> **caméra vers monde confirmé par le code**. Matrice S = glm::mat2(c, d, e, 1) rangée
    colonne par colonne -> S = [[e, g], [f, 1]] avec nos noms (corrigé dans les notes).
  - Test de convention SIFT + estimate.py (20 paires i, i+5, i dans 5-62) : erreur de pose médiane
    24,2° avec inv(T2)@T1 contre 24,1° avec inv(T1)@T2 -> **ne tranche pas** : rotations < 1,3°,
    donc les deux conventions ne diffèrent que par le signe de t, que la métrique ignore.
  - Test de transfert par la profondeur (point SIFT -> 3D avec depth.tiff -> pose GT -> image 2) :
    **inv(T2)@T1 : 14,8 px médian, inv(T1)@T2 : 91,9 px, 0 % < 3 px** -> convention tranchée.
    Avec un test de Lowe plus strict (0,6) : 4,8 px contre 52,5 px. Distribution bimodale : les bons
    matches tombent à 1-5 px, le reste = faux matches SIFT. Décaler les poses de ±2 images ne change
    rien (pas de désynchronisation). Ordre de S (officiel ou transposé) : indiscernable (14,84 vs 14,80 px).
  - Lignes épipolaires GT (paires 20-30 et 45-55) : distance point-ligne médiane 9,4 px et 2,5 px ;
    24 % et 40 % des matches SIFT à < 2 px. Le dessin ne montre que des matches à < 5 px (choix
    fait pour ne pas dessiner les faux matches : la figure ne prouve donc rien seule, les chiffres oui).
  - SIFT sur C3VD corrigé : seulement 20 à 75 matches par paire, 7 à 28 inliers, erreur de pose
    médiane 24° : SIFT est faible ici (premier indice pour l'hypothèse, à confirmer avec plus de paires).
- 28 oct 2026 (fin de session 3) : `scripts/checks/c3vd_error_plots.py` -> 4 graphiques de répartition
  des erreurs (`results/figures/checks/c3vd_errors_*.png`) ; `results/README.md` = aide-mémoire
  (ce qu'est chaque figure, comment la lire, commandes pour tout refaire).
- 11 nov 2026 (étape 3) : données complètes : 4 vidéos C3VD (148, 194, 235, 250 images, une pose par
  image, 16 valeurs par ligne) et 13 scènes ETH3D (454 images, toutes PINHOLE, taille = calibration,
  pas d'orientation EXIF). Les 3 nouvelles vidéos C3VD sont corrigées (`01b`).
  - `geometry.py` : `quaternion_to_rotation`, `angle_between_deg`, directions de visée (2 conventions).
  - `datasets/eth3d.py` : lecture COLMAP, K et points 2D passés en convention OpenCV (−0,5 px),
    réduction image + K (`load_image_resized`, INTER_AREA, plus grand côté = `image.long_side`).
    Reprojection des points 3D sur 2 images réduites : écart médian **0,12 et 0,19 px**
    (`scripts/checks/eth3d_check.py`, image regardée : points sur les bons détails).
  - `datasets/c3vd.py` : `read_depth_mm` et `depth_path` (déplacés depuis `c3vd_check.py`) ;
    `c3vd_undistort.undistort_depth` (plus proche voisin).
  - `pairs.py` + `scripts/01_make_pairs.py` -> `data/pairs/eth3d.csv` et `data/pairs/c3vd.csv` :
    **150 paires par niveau et par dataset (450 + 450)**. Médianes ETH3D : angle de vue 7,8 / 14,9 / 24,1°,
    recouvrement 0,46 / 0,44 / 0,38. Médianes C3VD : distance 1,9 / 4,5 / 7,8 mm, rotation 2,1 / 3,9 / 6,1°,
    recouvrement 0,77 / 0,56 / 0,38. Figures : `results/figures/pairs_histograms.png` (versionnée),
    planches `results/figures/checks/pairs_*.png` ; mode d'emploi dans `results/README.md`.
  - **43 tests passent** (nouveaux : `test_eth3d.py` dont 1 sur données réelles, `test_pairs.py`, 3 dans
    `test_geometry.py`).

## Reste
- Étape 0 : créer le dépôt GitHub et pousser (reporté volontairement).
- Étape 2b : l'utilisateur doit regarder les figures (`results/figures/checks/`, mode d'emploi dans
  `results/README.md`) pour valider à l'œil.
- Étape 3 : l'utilisateur doit regarder les planches de paires (`results/figures/checks/pairs_*.png`).
  Claude a regardé ETH3D facile/difficile et C3VD difficile, pas les niveaux moyens ni C3VD facile.
- **Prochaine étape : 4a** (chaîne complète avec SIFT : `matchers/base.py`, `sift.py`, `cache.py`,
  scripts 02-04). ETH3D : les images sont réduites à la volée (~0,2 s/image) ; envisager un cache
  d'images réduites si c'est trop lent à l'étape 5.
- **Option (additionnel) : C3VDv2** pour élargir le jeu médical (même endoscope, 169 vidéos avec vérité
  terrain, 2 formes de côlon, paires propre / débris v2-v3 à trajectoire identique). Détails, liens et
  points à vérifier (pose annoncée **ligne par ligne**, nouveau fichier de calibration) dans
  `docs/plan_projet.md`, section 6. Rien de téléchargé. À faire seulement après les runs principaux.
- Proposition (PDF/docx) : toujours les anciennes infos (convention, calibration, SERV-CT, 300-500 paires).
- Calendrier : en retard d'environ une semaine (étape 4 prévue finie le 9 nov, runs complets le 15).

## Décisions
- Racine du dépôt = `Project/` (pas de sous-dossier `posebench/`) ; le code est dans `src/posebench/`.
- `opencv-contrib-python` plutôt qu'`opencv-python` : donne accès à `cv2.omnidir` (plan B C3VD).
- PyTorch installé depuis PyPI (roues avec CUDA incluses).
- Convention interne de pose relative = celle de `cv2.recoverPose` : X2 = R @ X1 + t (caméra 1 -> caméra 2).
- Erreur de translation = min(angle, 180 − angle), comme SuperGlue/LoFTR/LightGlue.
- AUC = implémentation standard SuperGlue (interpolation linéaire), pour comparer à la littérature.
- Estimation en coordonnées normalisées par K (gère K1 ≠ K2) ; seuil RANSAC en px divisé par la
  focale moyenne. Si OpenCV renvoie plusieurs E, on garde celle qui a le plus de points valides.
- Translation nulle -> erreur (ValueError) : ces paires doivent être exclues à la sélection des paires.
- 28 oct (étape 2a) : correction C3VD vers une image pinhole **1024 x 1024 px, 90° de champ (±45°),
  K = [[512, 0, 511.5], [0, 512, 511.5], [0, 0, 1]]**. Champ et taille à mettre dans `configs/default.yaml`.
  `cv2.omnidir` abandonné comme plan B (modèle de Mei, pas Scaramuzza) : on écrit le modèle nous-mêmes.
  Fait en 2b : `c3vd.undistort_fov_deg: 90` dans la config, côté = `image.long_side`.
- 28 oct (étape 2b) : modèle C3VD recopié du code de rendu officiel (S = [[e, g], [f, 1]]) ; inversion
  du polynôme par table angle -> ρ (pas 0,05 px). Images corrigées calculées une fois (`01b`).
- 28 oct (étape 2b) : la convention C3VD se vérifie par **transfert via la profondeur**, pas par
  SIFT + estimate.py (qui ne voit pas le signe de t quand la rotation est faible).
- 28 oct : `results/figures/checks/` non versionné (régénérable, voir `results/README.md`).
- 28 oct (étape 2a) : paires C3VD choisies d'après le **mouvement réel** (distance mm / angle),
  pas d'après un écart k fixe. Critère fixé le 11 nov (ci-dessous) ; `c3vd_frame_gaps` supprimé.
- 11 nov (étape 3) : critères de paires (tous dans `configs/default.yaml`, section `pairs`) :
  - ETH3D : niveau = angle entre directions de visée [5,10[ / [10,20[ / [20,30[ ; ≥ 100 points 3D communs
    **et** ≥ 5 % de recouvrement (choix de l'utilisateur, plutôt que 10 %) ; rotation ≤ 40° (exclut
    10 paires où une photo est prise penchée, ~90° autour de l'axe : avantage injuste pour SIFT) ;
    **répartition équilibrée entre scènes** (plafond qui monte tout seul ; sinon `facade` = 55 %,
    maintenant 71 / 450 = 16 %).
  - C3VD : images clés (≥ 0,25 mm ou ≥ 0,5° depuis la dernière gardée, enlève les phases immobiles) ;
    niveau = distance parcourue [1,3[ / [3,6[ / [6,12[ mm ; recouvrement ≥ 0,3, calculé avec la
    profondeur, **plus petit des deux sens** (dans un seul sens, une caméra qui recule donnait 1,0) ;
    tirage proportionnel entre vidéos (`balance_scenes: false`, non discuté).
  - Graine `seed: 0` pour le tirage ; colonnes du CSV : dataset, scene, image1, image2 (chemins relatifs
    au dépôt ; ETH3D = JPEG bruts, C3VD = images corrigées), level, view_angle_deg, rotation_deg,
    baseline (mm pour C3VD, unités COLMAP pour ETH3D), overlap, n_covisible.

## Problèmes ouverts
- Niveaux non équivalents entre datasets : C3VD tourne peu (rotation médiane 2-6°) contre 8-25° pour
  ETH3D ; la difficulté C3VD vient surtout de l'avancée dans le côlon. À dire dans le rapport ; l'écart
  de domaine se calcule sur toutes les paires.
- C3VD : paires difficiles surtout dans `desc_t4_a` (105 / 150), aucune dans `trans_t3_a` (caméra presque
  immobile). Équilibrer les vidéos ? Pas décidé.
- ETH3D : la scène `terrains` ne donne aucune paire (angles < 5° ou > 60°) -> 12 scènes. L'angle de vue
  ne mesure pas toute la difficulté (paire « facile » à 8° avec grand déplacement et 25 % de recouvrement).
  Unités ETH3D (mètre ?) non vérifiées : seules les directions servent, sans importance pour la métrique.
- Recouvrement C3VD : ne tient pas compte des occlusions (plis qui cachent une zone).
- Disque : 60 Go libres le 11 nov (C3VD 18 Go + ETH3D 5,6 Go décompressés). Les archives d'origine sont
  encore dans `~/Downloads` (à supprimer ou non : choix de l'utilisateur).
- C3VD : précision de la vérité terrain inconnue : les bons matches SIFT tombent à 1-5 px du point
  prédit, pas à < 1 px (vient-elle de la pose GT, de la profondeur, de SIFT ?). Si la GT n'est
  précise qu'à quelques pixels, l'AUC@5° sera bruitée sur C3VD : à signaler dans le rapport.
- C3VD : mouvement surtout le long de l'axe de visée (épipole au centre de l'image) : la direction de
  translation y est difficile à estimer pour toutes les méthodes. À garder en tête pour l'analyse.
- C3VD : unités mm seulement probables (cohérent : profondeur en mm donne un bon transfert). Profil de
  mouvement (11 nov) : toutes les vidéos ont de longues phases presque immobiles ; images clés gardées :
  `desc_t4_a` 61 / 148, `trans_t2_a` 63 / 194, `trans_t2_c` 44 / 235, `trans_t3_a` 32 / 250. Profondeur
  médiane de la scène : 15 à 20 mm.
- Seuil RANSAC 1 px peut-être strict : en synthétique avec 1 px de bruit, 209 / 350 vrais matches
  gardés (pose quand même bonne). À revoir à l'étape 5 (essais sur 50 paires).
- Non testé : le cas « plusieurs E renvoyées » ; transfert par la profondeur sur les 3 autres vidéos C3VD
  (convention validée sur `trans_t2_a` seulement) ; aucun matcher sur ETH3D.
- `scripts/checks/c3vd_check.py` contient une petite fonction SIFT provisoire (`sift_matches`) :
  la remplacer par `matchers/sift.py` à l'étape 4a pour qu'il n'y ait qu'un seul SIFT.
- Validateur de couleurs des graphiques non lancé (Node absent) : couleurs prises dans une palette
  de référence déjà validée.
- 3 paquets OpenCV coexistent (opencv-python, -headless, -contrib, tous 5.0.0.93, tirés par
  romatch/albumentations). `cv2.omnidir` présent ; s'il disparaît après une réinstallation :
  `pip install --force-reinstall --no-deps opencv-contrib-python`.
- Versions exactes des paquets à figer dans `environment.yml` une fois tout validé.
- Poids des modèles (SuperPoint/LightGlue, LoFTR, RoMa) pas encore téléchargés ni testés.
