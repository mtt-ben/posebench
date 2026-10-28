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

## Reste
- Étape 0 : créer le dépôt GitHub et pousser (reporté volontairement).
- Étape 2b : l'utilisateur doit regarder les figures (`results/figures/checks/`, mode d'emploi dans
  `results/README.md`) pour valider à l'œil.
- `docs/plan_code.md` parle encore de l'écart k = 5/15/30 pour C3VD (tableau des modules, prompt de
  l'étape 3) et la config garde `c3vd_frame_gaps` : à corriger à l'étape 3 avec le critère de mouvement.
- Proposition (PDF/docx) : toujours les anciennes infos (convention, calibration, SERV-CT).
- Avant l'étape 3 : les 3 autres vidéos C3VD (`desc_t4_a`, `trans_t2_c`, `trans_t3_a`) dans
  `data/raw/c3vd/<nom>/` ; ETH3D décompressé dans `data/raw/eth3d/`.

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
  pas d'après un écart k fixe. Critère à fixer à l'étape 3 ; `c3vd_frame_gaps` de la config à remplacer.

## Problèmes ouverts
- Disque : le projet est maintenant sur une partition avec ~85 Go libres (28 oct) ; une vidéo C3VD
  décompressée pèse ~4 Go, donc le problème de place semble réglé (à surveiller avec ETH3D).
- C3VD : précision de la vérité terrain inconnue : les bons matches SIFT tombent à 1-5 px du point
  prédit, pas à < 1 px (vient-elle de la pose GT, de la profondeur, de SIFT ?). Si la GT n'est
  précise qu'à quelques pixels, l'AUC@5° sera bruitée sur C3VD : à signaler dans le rapport.
- C3VD : mouvement surtout le long de l'axe de visée (épipole au centre de l'image) : la direction de
  translation y est difficile à estimer pour toutes les méthodes. À garder en tête pour l'analyse.
- C3VD : unités mm seulement probables (cohérent : profondeur en mm donne un bon transfert). Profil de mouvement
  des 3 autres vidéos inconnu : si elles ont aussi de longues phases immobiles, il y aura peu de paires
  utiles (~60 images utiles dans `trans_t2_a`).
- Seuil RANSAC 1 px peut-être strict : en synthétique avec 1 px de bruit, 209 / 350 vrais matches
  gardés (pose quand même bonne). À revoir à l'étape 5 (essais sur 50 paires).
- Non testé : le cas « plusieurs E renvoyées » ; les 3 autres vidéos C3VD ; tout ETH3D.
- `scripts/checks/c3vd_check.py` contient une petite fonction SIFT provisoire (`sift_matches`) :
  la remplacer par `matchers/sift.py` à l'étape 4a pour qu'il n'y ait qu'un seul SIFT.
- Validateur de couleurs des graphiques non lancé (Node absent) : couleurs prises dans une palette
  de référence déjà validée.
- 3 paquets OpenCV coexistent (opencv-python, -headless, -contrib, tous 5.0.0.93, tirés par
  romatch/albumentations). `cv2.omnidir` présent ; s'il disparaît après une réinstallation :
  `pip install --force-reinstall --no-deps opencv-contrib-python`.
- Versions exactes des paquets à figer dans `environment.yml` une fois tout validé.
- Poids des modèles (SuperPoint/LightGlue, LoFTR, RoMa) pas encore téléchargés ni testés.
- ETH3D : `ERR_EMPTY_RESPONSE` chez l'utilisateur, non résolu.
