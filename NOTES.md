# NOTES — journal du projet

> Mis à jour à la fin de chaque session : fait / reste / décisions / problèmes ouverts.

## Fait
- 28 oct 2026 (étape 0) : dépôt git initialisé à la racine `Project/` ; arborescence de la
  section 3 créée (fichiers vides avec docstring) ; `CLAUDE.md`, `.gitignore`,
  `environment.yml`, `pyproject.toml`, `configs/default.yaml`, `scripts/00_check_env.py`.
- Environnement conda `posebench` créé ; `00_check_env.py` tourne : Python 3.11.18,
  PyTorch 2.14.1+cu130, opencv 5.0.0, kornia 0.9.0, lightglue et romatch importés. GPU non dispo.
- pytest : aucun test pour l'instant (normal, pas encore de code de géométrie).
- Premier commit fait.

## Reste
- Étape 0 : installer le pilote NVIDIA (`sudo ubuntu-drivers install` + redémarrage),
  relancer `00_check_env.py` pour confirmer le GPU ; créer le dépôt GitHub et pousser.
- Étape 1 : geometry.py, estimate.py, metrics.py + test synthétique.

## Décisions
- Racine du dépôt = `Project/` (pas de sous-dossier `posebench/`) ; le code est dans `src/posebench/`.
- `opencv-contrib-python` plutôt qu'`opencv-python` : donne accès à `cv2.omnidir` (plan B C3VD).
- PyTorch installé depuis PyPI (roues avec CUDA 12 incluses).

## Problèmes ouverts
- Machine : PC portable, GPU NVIDIA RTX 4060 Max-Q/Mobile (8 Go), 14 Go RAM.
  **Pilote NVIDIA non installé** (pilote libre `nouveau` actif) -> CUDA indisponible.
  Recommandé : `sudo ubuntu-drivers install` (nvidia-driver-595-open) puis redémarrage.
- PyTorch installé = 2.14.1+cu130 (CUDA 13) : demande un pilote NVIDIA >= 580 (595 recommandé : OK).
- 3 paquets OpenCV coexistent (opencv-python, -headless, -contrib, tous 5.0.0.93, tirés par
  romatch/albumentations). Pour l'instant `cv2.omnidir` est bien présent ; si un jour il disparaît
  après une réinstallation : `pip install --force-reinstall --no-deps opencv-contrib-python`.
- Versions exactes des paquets à figer dans `environment.yml` une fois tout validé.
- Poids des modèles (SuperPoint/LightGlue, LoFTR, RoMa) pas encore téléchargés ni testés.
