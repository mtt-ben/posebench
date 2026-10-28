# posebench — mémoire du projet pour Claude Code

## But du projet
On compare quatre méthodes de mise en correspondance d'images (SIFT, SuperPoint+LightGlue,
LoFTR, RoMa) pour estimer la pose relative entre deux caméras (rotation R et direction de t).
On les évalue sur des images naturelles (ETH3D) et endoscopiques (C3VD), avec exactement
le même pipeline et les mêmes réglages. La question : les méthodes profondes gardent-elles
leur avantage sur SIFT en endoscopie ?

## Documents de référence
@docs/plan_projet.md
@docs/plan_code.md
@NOTES.md

## Règles
- Réponses en **français**, simples (l'utilisateur est étudiant en biomédical, pas ingénieur).
  Noms de code (variables, fonctions, fichiers) en **anglais**, commentaires en **français**.
- Tous les réglages dans `configs/default.yaml`, **jamais en dur** dans le code.
- Toute fonction de géométrie a un **test pytest** (`tests/`).
- **Ne jamais modifier ni supprimer `data/raw/`** (données brutes téléchargées à la main).
- Toujours dire ce qui a été **testé** et ce qui ne l'a **pas** été.
- Fin de session : **commit git** + mise à jour de `NOTES.md` (fait / reste / décisions / problèmes ouverts).

## Repères pratiques
- Environnement : `conda activate posebench` (défini dans `environment.yml`).
- Vérifier l'installation : `python scripts/00_check_env.py`.
- Tests : `pytest`.
- Code réutilisable dans `src/posebench/`, étapes numérotées dans `scripts/` (à lancer dans l'ordre).
