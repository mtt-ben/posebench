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
- 11 nov 2026 (étape 4a) : chaîne complète avec SIFT. `matchers/base.py` (interface commune, plafond
  max_matches = meilleurs scores), `matchers/sift.py`, `cache.py` (.npz par paire ; dossier = méthode +
  empreinte des réglages), `loading.py` (images + K + vérité terrain d'une paire, le même pour tous),
  `estimate.evaluate_matches` (graine RANSAC par paire, échec = 180°), scripts `02` (cache, reprise),
  `03` (`results/poses.csv`), `04` (`results/tables/metrics.csv`, `domain_gap.csv`). Relancer 02 :
  0,0 s ; relancer 03 : `poses.csv` identique à l'octet près. `c3vd_check.py` utilise le SIFT du
  benchmark (mêmes chiffres qu'en 2b).
- 11 nov 2026 (étape 4b) : `matchers/sp_lightglue.py`, `loftr.py`, `roma.py`, `torch_base.py`
  (GPU, temps après synchronisation, pic de mémoire GPU par paire). Poids téléchargés sans compte
  (SuperPoint, LightGlue, LoFTR outdoor, RoMa outdoor, DINOv2 ; 1,7 Go dans `~/.cache/torch/hub`).
  `scripts/checks/matchers_check.py` : test de convention (transformation connue), 1 paire par dataset,
  temps, mémoire, dessins `results/figures/checks/matches_*.png`. `tests/test_deep_matchers.py` :
  3 tests (sautés sans GPU / poids / données) ; **53 tests passent**.
  - Résultat provisoire, 5 paires par niveau (15 par dataset) — AUC@10 ETH3D / C3VD / écart :
    RoMa 94,8 / 77,2 / −17,6 ; SP+LightGlue 84,1 / 74,0 / −10,1 ; LoFTR 83,2 / 73,5 / −9,7 ;
    SIFT 54,3 / 26,8 / −27,5. Ordre ETH3D plausible (RoMa > SP+LG ≈ LoFTR > SIFT). Aucun échec.
    Les méthodes profondes estiment bien la translation sur C3VD (~2°) : le 18° de SIFT vient surtout
    de son faible nombre d'inliers (~8).
  - Temps / mémoire GPU (RTX 4060 Laptop) : SP+LG 0,09 s / 0,6 Go ; LoFTR 0,4-0,5 s / 2,2-3,2 Go ;
    RoMa 1,0 s / 4,4 Go ; SIFT 0,15 s (CPU).
- 11 nov 2026 (étape 5) : **runs complets faits, config figée** (aucune valeur changée ; en-tête de
  `configs/default.yaml`). 450 paires x 2 datasets x 4 méthodes = 3600 lignes dans `results/poses.csv`,
  aucune erreur dans les logs (`results/logs/`, non versionnés), **aucun échec de pose**. **55 tests passent.**
  - Résultat (AUC@5 / @10 / @20, tous niveaux) — ETH3D : RoMa 97,0 / 98,4 / 99,2 ; LoFTR 93,4 / 96,1 / 97,6 ;
    SP+LG 91,5 / 94,9 / 96,9 ; SIFT 77,0 / 84,3 / 89,3. C3VD : RoMa 53,6 / 74,0 / 86,0 ; LoFTR 49,5 / 71,6 / 84,7 ;
    SP+LG 45,4 / 67,2 / 81,5 ; SIFT 20,0 / 34,5 / 46,7. **Écart de domaine AUC@10 : RoMa −24,4 ; LoFTR −24,5 ;
    SP+LG −27,7 ; SIFT −49,8.**
  - Durée réelle du matching (600 paires par méthode, les 300 autres déjà en cache) : SP+LG 3 min, SIFT 4 min,
    LoFTR 7,5 min, RoMa 14,5 min ; 03 sur 3600 lignes ~5 min.
  - **Défaut corrigé dans `estimate.py`** : on passait à OpenCV des points normalisés (divisés par la focale).
    `USAC_MAGSAC` y est moins bon qu'en pixels (le RANSAC classique donne exactement les mêmes chiffres dans
    les deux unités : le problème vient de MAGSAC d'OpenCV, pas de notre géométrie). Maintenant : points
    normalisés x focale moyenne, K virtuel diag(f, f, 1), seuil en px. Effet sur 150 paires, AUC@10 :
    SIFT ETH3D 65,0 -> 83,2 ; LoFTR ETH3D 88,8 -> 95,8 ; SIFT C3VD 26,1 -> 33,3 ; RoMa C3VD 74,7 -> 73,6.
    Après correction, le seuil (0,25 à 2 px) ne change presque plus rien. 2 nouveaux tests.
  - **Précision de la vérité terrain C3VD** (`scripts/checks/c3vd_gt_precision.py`, 450 paires, matches RoMa,
    pose PnP avec la profondeur comparée à la vérité terrain) : écart médian **0,23° en rotation, 2,3° en
    direction de translation, 0,36 mm en position** (0,25 / 0,37 / 0,43 mm par niveau). Erreur de transfert
    des bons matches : 5,9 px avec la pose GT contre 1,2 px avec la pose PnP.
  - **Convention `inv(T2) @ T1` validée sur les 4 vidéos** : meilleure sur 450 / 450 paires.
  - **Reproductibilité** (`scripts/checks/reproducibility_check.py`) : 12 paires par méthode recalculées
    dans un nouveau programme = mêmes matches et même pose (écart 0) ; `poses.csv` identique à l'octet près
    sur deux passages de 03.

- 19 nov 2026 (étape 6) : tableau final, figures et galerie d'échecs. Aucun réseau relancé (tout depuis
  `poses.csv` et le cache). **58 tests passent.**
  - `04_metrics.py` écrit aussi `tables/final_table.csv/.tex` (booktabs, meilleure AUC en gras) et
    `tables/domain_gap.tex`. Section `figures` ajoutée à la config (couleurs, ordre, noms ; sans effet sur
    les chiffres). `plotting.py` = style commun (+ `tests/test_plotting.py`). `epipolar_distance_px` déplacée
    de `matchers_check.py` vers `geometry.py` (+ 1 test).
  - `05_figures.py` : `auc_curves.png` (avec courbe du bruit de la vérité terrain sur C3VD),
    `domain_gap.png`, `auc_by_level.png`, `c3vd_error_vs_baseline.png`. `06_failures.py` :
    `c3vd_failures.png` + `tables/c3vd_failures.csv`. Mode d'emploi : `results/README.md`. Figures regardées
    par Claude (étiquettes corrigées) ; **pas encore par l'utilisateur**.
  - Échecs C3VD (erreur > 10°) : SIFT 209 / 450, SP+LG 33, LoFTR 15, RoMa 15. **153 paires ratées par SIFT
    seul** (peu de matches : médiane 32, 11 inliers). **15 paires ratées par les 4 méthodes**, toutes dans
    `trans_t2_c`, niveau facile : matches RoMa justes à l'œil (> 1500 inliers / 2048) mais en désaccord
    avec la vérité terrain.
  - **Dérive de la vérité terrain dans `trans_t2_c` (indice fort, non prouvé)** : écart de position vérité
    terrain / PnP (RoMa) selon l'écart en images : ~0,15 mm (< 30 images), ~0,3 mm (30-100), ~0,63 mm (> 100).
    Les 15 paires « tout le monde rate » associent début et fin de vidéo, avec ~1 mm de déplacement.

- 19 nov 2026 (recalcul sans dérive, avant l'étape 7) : AUC@10 C3VD / écart de domaine sur 3 sous-ensembles.
  Toutes (450) : RoMa 74,0 / −24,4 ; LoFTR 71,6 / −24,5 ; SP+LG 67,2 / −27,7 ; SIFT 34,5 / −49,8.
  Écart ≤ 100 images (372) : 79,8 / −18,6 ; 77,0 / −19,1 ; 72,4 / −22,5 ; 39,6 / −44,7.
  Sans `trans_t2_c` (336) : 79,6 / −18,8 ; 77,6 / −18,5 ; 75,7 / −19,2 ; 45,2 / −39,1.
  -> **classement inchangé, SIFT perd toujours ~2 fois plus** ; mais sans `trans_t2_c`, les 3 méthodes
  profondes sont presque à égalité (l'avance de RoMa/LoFTR sur SP+LG vient en partie de cette vidéo).
- 19 nov 2026 (étape 7, version 2 à la demande de l'utilisateur) : `docs/oral.md` refait en 2 parties,
  (1) le travail et les 4 hypothèses de départ formulées comme des prédictions, sans résultats, (2) analyse
  hypothèse par hypothèse avec verdict (H1 ✔, H2 ✔, H3 ✔ contre SIFT / ~ contre SP+LG, H4 ✘ mouvements / non
  testée pour les reflets). Nouvelle figure `c3vd_robustness.png` (dans `05_figures.py`). Version 1 :
  `docs/oral.md` (plan de 10 slides avec durées et figures, chiffres de secours,
  10 questions + bonus, liste à faire avant le 25).
  `scripts/07_slides_kit.py` -> `results/slides_kit.zip` (non versionné, 28 Mo) : oral.md, figures, dessins de
  matches, correction fisheye, 2 images d'exemple, schéma du pipeline généré depuis la config, tableaux,
  LISEZMOI.txt (quel fichier sur quelle slide, couleurs, crédits des datasets).
- 21 nov 2026 : `docs/oral_en.md` = traduction anglaise de `docs/oral.md` (v2), chiffres avec point décimal ;
  ajoutée au kit (`07_slides_kit.py`). Si `oral.md` change, mettre aussi à jour `oral_en.md`.
- 21 nov 2026 : **kit des slides entièrement en anglais** -> `results/slides_kit_en.zip` (dézippé dans
  `results/slides_kit_en/`, non versionné) : figures, dessins de matches, correction fisheye, schéma du pipeline,
  tableaux (CSV + LaTeX, point décimal), noms de dossiers et de fichiers, `README.txt`, `oral_en.md`. Option
  `--lang en` ajoutée à 01 (`--plot-only`), 04, 05, 06, `c3vd_drift_check`, `matchers_check`, `c3vd_check`,
  07 ; sorties dans des sous-dossiers `en/` ; commandes dans `results/README.md`. Textes FR inchangés (figures
  et tableaux FR identiques à l'octet près). `plotting.py` : `num`, `lang_dir`, `level_label` (+ 2 tests) ;
  config : `figures.level_labels_en`. **60 tests passent.** Figures anglaises regardées par Claude (toutes sauf
  6 des 8 dessins de matches) ; pas encore par l'utilisateur. Les dessins de matches anglais viennent d'un
  nouveau passage des réseaux (reproductibilité vérifiée le 11 nov, comparaison au FR non faite) ; temps affichés
  pouvant différer un peu du FR.
- 22 nov 2026 : `auc_curves.png` aussi en **deux images séparées** (`auc_curves_eth3d.png`, `auc_curves_c3vd.png`,
  FR et EN, même échelle 0-100 %) pour les slides 6 et 7 ; ajoutées aux deux kits ; `oral.md` / `oral_en.md` et
  `LISEZMOI.txt` / `README.txt` mis à jour. Figure double inchangée (octet près). Regardées : C3VD EN, ETH3D FR.
- 24 nov 2026 : courbe grise « bruit de la vérité terrain » **retirée des courbes d'AUC C3VD anglaises**
  (`auc_curves_c3vd.png` et panneau C3VD de `auc_curves.png`, dans `results/figures/en/` et le kit EN) ;
  réglage `figures.gt_noise_curve: {fr: true, en: false}`. Figures FR inchangées (octet près). `oral_en.md`
  (slide 7) : le bruit (~2°) est cité à l'oral, plus montré sur la figure. Kit EN refait et redézippé.
- 2 déc 2026 (étape 8, en partie) : brouillon du rapport, sections 1 à 6, dans `rapport/rapport_methodes.md`
  (+ copies de figures dans `rapport/figures/`), avec des passages `[À VÉRIFIER]` / `[À DÉCIDER]`.
  Finalité précisée par l'utilisateur (surface dense du côlon puis simulation de déformations), ajoutée à
  `docs/plan_projet.md` section 2. Session non notée ni commitée sur le moment (rattrapé le 5 déc).
- 5 déc 2026 : `.gitignore` remanié. **`rapport/` reste en local, jamais sur git.** Dans `results/`, git ne
  suit plus que `README.md`, `poses.csv` et `tables/` ; **toutes les figures sont ignorées** (refaites sans
  GPU avec 05, 06 et `scripts/checks/`). Fichiers retirés du suivi seulement (toujours sur le disque) ;
  l'historique git n'est pas réécrit (les anciens commits contiennent encore les figures, `.git` = 17 Mo).
- 5 déc 2026 : `README.md` global (cours, question, résultats, limites, reproduction).
- 5 déc 2026 : **fichiers anglais générés supprimés** à la demande de l'utilisateur : `results/figures/en/`,
  `results/figures/checks/en/`, `results/tables/en/`, kit EN (`slides_kit_en.zip` et dossier), `docs/oral_en.md`,
  et `oral_en.md` / `pipeline_en.png` du kit FR (kit FR refait, 28 Mo). Le code `--lang en` est gardé (non
  testé depuis ; le kit EN n'aurait plus de plan d'oral). `07_slides_kit.py` ne réclame plus `oral_en.md`.

## Reste
- ~~Recalcul C3VD sans la dérive~~ **fait le 19 nov** (`scripts/checks/c3vd_drift_check.py`,
  `results/tables/c3vd_drift_check.csv`), voir « Fait ».
- **Oral : mercredi 25 novembre 2026**, slides en PDF sur Moodle avant 9 h ce jour-là ; viser des slides
  prêtes le 23 nov.
- Étape 0 : créer le dépôt GitHub et pousser (reporté volontairement).
- Étape 2b : l'utilisateur doit regarder les figures (`results/figures/checks/`, mode d'emploi dans
  `results/README.md`) pour valider à l'œil.
- Étape 3 : l'utilisateur doit regarder les planches de paires (`results/figures/checks/pairs_*.png`).
  Claude a regardé ETH3D facile/difficile et C3VD difficile, pas les niveaux moyens ni C3VD facile.
- Étape 4b : l'utilisateur doit regarder les dessins de matches (`results/figures/checks/matches_*.png`).
  Claude a regardé RoMa / C3VD et SP+LightGlue / ETH3D seulement.
- Étape 6 : l'utilisateur doit regarder les 5 figures de `results/figures/` et la galerie.
- Étape 7 : `docs/oral.md` écrit (10 slides, figures, 10 questions). Reste pour l'utilisateur : la liste
  « À faire avant le 25 » en bas de `docs/oral.md` (données d'entraînement des réseaux, politique IA du cours,
  schéma du pipeline, répétition, dépôt Moodle).
- **Prochaine étape : 8** (README, relecture du code, brouillon méthodes/résultats) ; rapport le 8 déc.
- Gain de temps optionnel : `03_estimate.py` construit chaque matcher (charge les poids, ~10 s) juste pour
  lire ses réglages.
- **Option (additionnel) : C3VDv2** pour élargir le jeu médical (même endoscope, 169 vidéos avec vérité
  terrain, 2 formes de côlon, paires propre / débris v2-v3 à trajectoire identique). Détails, liens et
  points à vérifier (pose annoncée **ligne par ligne**, nouveau fichier de calibration) dans
  `docs/plan_projet.md`, section 6. Rien de téléchargé. À faire seulement après les runs principaux.
- Proposition (PDF/docx) : toujours les anciennes infos (convention, calibration, SERV-CT, 300-500 paires).
- Calendrier (19 nov) : étape 6 finie le 19 nov (prévue le 20) ; recalcul sans dérive puis étape 7 ; slides le 23 nov,
  oral le 25 nov ; rapport le 8 déc au plus tard.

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

- 11 nov (étape 4) : identifiant de paire `dataset/scène/image1_image2` ; cache
  `results/matches/<méthode>-<empreinte des réglages>/` (changer un réglage = nouveau dossier).
  Temps = matching seul (sans lecture des images), après synchronisation du GPU.
- 11 nov (étape 4b) : différences entre méthodes, gardées volontairement (= implémentations officielles) :
  - couleur : SIFT, SuperPoint, LoFTR en niveaux de gris ; **RoMa en couleur** ;
  - taille : toutes reçoivent la même image (plus grand côté 1024 px) ; **LoFTR** : coupe ≤ 7 px en bas /
    à droite (multiples de 8 ; ETH3D 1024 x 682 -> 1024 x 680), sans redimensionner ; **RoMa** redimensionne
    en interne en carré (560 puis 864 px) sans garder les proportions, coordonnées ramenées à l'image
    d'origine ; réduction interne de SuperPoint désactivée (`resize=None`) ;
  - choix des matches sous le plafond 2048 : LoFTR = les plus confiants ; RoMa = `model.sample` officiel
    (tirage pondéré par la confiance, réparti dans l'image ; graine fixe) ; SIFT et SP+LG restent sous le
    plafond (40-400 et 200-1000 matches) ;
  - réglages SP+LG : 2048 points par image, seuils par défaut du paquet ; LoFTR et RoMa : poids outdoor ;
  - RoMa : extension compilée `local_corr` absente -> version PyTorch pur du même calcul
    (`roma_custom_corr: false`, comme romatch sur Windows / macOS) : ~1 s par paire ;
  - RoMa : coordonnées converties de « coin du pixel » vers « centre du pixel » (−0,5 px), vérifié.
- 11 nov (étape 4b) : **décalages sous-pixel des implémentations officielles non corrigés.** Le test de
  convention « échelle 0,5 » mesure un décalage de convention de pixels présent dans les deux images :
  LoFTR ≈ +0,5 px (x et y), SuperPoint ≈ −0,5 px (x seulement), SIFT ≈ +0,25 px, RoMa ≈ 0. Effet simulé sur
  la pose (scène synthétique, mouvement latéral ou vers l'avant) : ≤ 0,003° en rotation, ≤ 0,08° en
  translation, négligeable devant les seuils d'AUC (5°). On garde les méthodes telles que fournies.
- 11 nov (étape 5) : **config figée** sans changement de valeur. `estimate.py` : points en pixels (caméra
  virtuelle de focale moyenne) pour `findEssentialMat` et `recoverPose` (remplace « coordonnées normalisées,
  seuil divisé par la focale »). Seuil RANSAC gardé à 1 px.

## Problèmes ouverts
- **Vérité terrain C3VD : plancher d'environ 2° en direction de translation** (0,36 mm en position). RoMa
  (2,0° d'erreur médiane) est déjà à ce plancher : l'AUC@5° C3VD mesure surtout ce bruit. Les paires
  « faciles » ont de moins bons scores que les « difficiles » pour toutes les méthodes (RoMa AUC@10 :
  61,8 / 77,9 / 82,7) car 0,36 mm pèse plus sur un déplacement de 1-3 mm. À dire dans le rapport.
  L'écart est en partie systématique (sur 150 paires : caméra 2 décalée de −0,16 ± 0,13 mm en x, dans les
  4 vidéos, vu aussi sans profondeur avec 3 matchers ; il ne change pas de signe avec le sens du mouvement,
  donc pas une simple erreur de point principal). **Cause non trouvée.** 19 nov : dans `trans_t2_c`, l'écart
  grandit avec le temps entre les deux images (dérive probable de l'enregistrement de la pose), voir « Fait ».
- ETH3D presque saturé pour les méthodes profondes (AUC@10 de 94,9 à 98,4) : elles s'y distinguent peu, et
  les niveaux de difficulté changent peu les scores (sauf pour SIFT : 87,0 / 85,8 / 80,7).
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
- C3VD : mouvement surtout le long de l'axe de visée (épipole au centre de l'image) : la direction de
  translation y est difficile à estimer pour toutes les méthodes. À garder en tête pour l'analyse.
- C3VD : unités mm seulement probables (cohérent : profondeur en mm donne un bon transfert). Profil de
  mouvement (11 nov) : toutes les vidéos ont de longues phases presque immobiles ; images clés gardées :
  `desc_t4_a` 61 / 148, `trans_t2_a` 63 / 194, `trans_t2_c` 44 / 235, `trans_t3_a` 32 / 250. Profondeur
  médiane de la scène : 15 à 20 mm.
- Non testé : le cas « plusieurs E renvoyées » (aucune paire ne l'a déclenché à ce jour) ; aucune
  paire en échec rencontrée sur données réelles (cas « échec = 180° » testé seulement en pytest) ;
  RoMa avec l'extension compilée `local_corr` (même calcul, non comparé ; à signaler dans le rapport).
- Tests des réseaux (`tests/test_deep_matchers.py`) : sautés sur une machine sans GPU ou sans poids
  téléchargés ; ils ne remplacent pas `scripts/checks/matchers_check.py`.
- Validateur de couleurs des graphiques non lancé (Node absent) : couleurs prises dans une palette
  de référence déjà validée.
- 3 paquets OpenCV coexistent (opencv-python, -headless, -contrib, tous 5.0.0.93, tirés par
  romatch/albumentations). `cv2.omnidir` présent ; s'il disparaît après une réinstallation :
  `pip install --force-reinstall --no-deps opencv-contrib-python`.
- Versions exactes des paquets à figer dans `environment.yml` une fois tout validé.
- Les messages d'avertissement des paquets (kornia, romatch, TIFF) encombrent la sortie des scripts :
  sans effet sur les résultats.
