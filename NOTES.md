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

## Reste
- Étape 0 : créer le dépôt GitHub et pousser (reporté volontairement).
- Étape 2a : l'utilisateur télécharge `cfhq190l_omnidirectional_params.zip` -> `data/raw/c3vd/calibration/`
  et `trans_t2_a` -> `data/raw/c3vd/trans_t2_a/` ; puis inspection (format pose.txt, modèle de calibration).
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

## Problèmes ouverts
- **Disque : seulement 17 Go libres.** C3VD (~6,5 Go zippé, autant décompressé) + ETH3D (taille
  non vérifiée) ne tiendront probablement pas : supprimer les archives après décompression,
  ou utiliser un disque externe (lien symbolique pour `data/raw/`).
- Seuil RANSAC 1 px peut-être strict : en synthétique avec 1 px de bruit, 209 / 350 vrais matches
  gardés (pose quand même bonne). À revoir à l'étape 5 (essais sur 50 paires).
- Non testé : le cas « plusieurs E renvoyées » ; rien encore sur données réelles ;
  convention C3VD `inv(T2) @ T1` validée seulement mathématiquement (à confirmer à l'étape 2b).
- 3 paquets OpenCV coexistent (opencv-python, -headless, -contrib, tous 5.0.0.93, tirés par
  romatch/albumentations). `cv2.omnidir` présent ; s'il disparaît après une réinstallation :
  `pip install --force-reinstall --no-deps opencv-contrib-python`.
- Versions exactes des paquets à figer dans `environment.yml` une fois tout validé.
- Poids des modèles (SuperPoint/LightGlue, LoFTR, RoMa) pas encore téléchargés ni testés.
- ETH3D : `ERR_EMPTY_RESPONSE` chez l'utilisateur, non résolu.
