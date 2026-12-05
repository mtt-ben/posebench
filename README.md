# posebench : matchers d'images et pose de caméra, photos naturelles contre endoscopie

Projet individuel du cours de **reconstruction 3D** [nom exact du cours et établissement à compléter],
automne 2026. Type de projet : **comparaison d'algorithmes** sur un même protocole.
Livrables : présentation orale (25 nov 2026) et rapport de 15 pages maximum (8 déc 2026).

## La question

Les méthodes récentes de mise en correspondance d'images (« matchers ») utilisent l'apprentissage profond
et ont été entraînées sur des photos de la vie courante. **Gardent-elles leur avantage sur la méthode
classique SIFT quand on passe à des images d'endoscopie** (coloscopie) ?

Pour le mesurer, on estime le **mouvement de la caméra entre deux images** (rotation et direction du
déplacement), puis on le compare au vrai mouvement connu.

## Ce qui est comparé

| Méthode | Type | Source |
|---|---|---|
| SIFT | classique (référence) | OpenCV |
| SuperPoint + LightGlue | appris, avec détecteur de points | paquet `lightglue` |
| LoFTR | appris, sans détecteur | Kornia (poids « outdoor ») |
| RoMa | appris, dense | paquet `romatch` (poids « outdoor ») |

Aucun réseau n'a été réentraîné. Le pipeline est **le même pour les 4 méthodes** et seule l'étape de
matching change : images réduites à 1024 px, 2048 matches au maximum, matrice essentielle avec RANSAC
(`USAC_MAGSAC`, seuil 1 px), puis `recoverPose`. Tous les réglages sont dans `configs/default.yaml`.

## Données

- **ETH3D** (photos naturelles) : 12 scènes, **450 paires**, en 3 niveaux selon l'angle entre les deux
  vues (5-10°, 10-20°, 20-30°).
- **C3VD** (coloscopie sur un fantôme en silicone) : 4 vidéos, **450 paires**, en 3 niveaux selon la
  distance parcourue (1-3, 3-6, 6-12 mm). Les images fisheye ont été corrigées par notre propre code
  (modèle de caméra de Scaramuzza).

Les données ne sont pas dans le dépôt : elles sont à télécharger à la main (licence CC BY-NC-SA 4.0 pour
les deux jeux).

## Résultats

Score principal : **AUC@10°**. Pour chaque paire, on garde la plus grande des deux erreurs (rotation ou
direction de translation), puis on mesure la part des paires dont l'erreur est faible, jusqu'à 10°.
Le score va de 0 à 100 % : plus il est haut, mieux c'est.

| Méthode | ETH3D | C3VD | Écart (C3VD − ETH3D) | Erreur médiane C3VD |
|---|---:|---:|---:|---:|
| RoMa | 98,4 | 74,0 | −24,4 | 2,0° |
| LoFTR | 96,1 | 71,6 | −24,5 | 2,3° |
| SuperPoint + LightGlue | 94,9 | 67,2 | −27,7 | 2,5° |
| SIFT | 84,3 | 34,5 | **−49,8** | 7,7° |

Ce qu'on en retient :

1. **Sur photos naturelles**, les méthodes apprises battent SIFT (RoMa > LoFTR ≈ SP+LightGlue > SIFT).
2. **En endoscopie, toutes les méthodes se dégradent, mais SIFT perd environ deux fois plus.** Sur cette
   surface lisse et peu texturée, SIFT ne trouve qu'environ 40 matches par paire (contre plusieurs
   centaines ou milliers pour les autres).
3. **Ce qui compte surtout, c'est l'apprentissage, plus que l'absence de détecteur.** Les trois méthodes
   apprises restent proches, et sans la vidéo `trans_t2_c`, dont la vérité terrain semble dériver, elles
   sont presque à égalité.
4. SuperPoint + LightGlue est environ 10 fois plus rapide que RoMa (0,1 s contre 1,2 s par paire sur un
   GPU RTX 4060 Laptop), pour une précision proche.

Résultats complets par niveau : `results/tables/final_table.csv` (et `.tex`). Les 3600 estimations
(900 paires x 4 méthodes) sont dans `results/poses.csv`.

## Limites à garder en tête

- **La vérité terrain de C3VD a elle-même un bruit d'environ 2°** en direction de translation. RoMa et
  LoFTR sont déjà à ce plancher, donc on ne peut pas mesurer mieux qu'eux sur C3VD.
- C3VD est un **fantôme rigide** et non du vrai tissu ; il n'y a que 4 vidéos.
- Les niveaux de difficulté ne sont pas équivalents entre les deux jeux : C3VD tourne peu (rotation
  médiane de 2 à 6°) et avance surtout dans le côlon.
- ETH3D est presque saturé pour les méthodes apprises (AUC@10 ≥ 95).
- L'effet des reflets n'a pas été testé, et aucun test statistique n'a été fait.

## Reproduire

```bash
conda env create -f environment.yml && conda activate posebench
pip install -e .
python scripts/00_check_env.py      # GPU, paquets, poids
pytest                              # 60 tests (géométrie, métriques, chargeurs...)

# données brutes dans data/raw/eth3d/ et data/raw/c3vd/ (téléchargement manuel)
python scripts/01b_undistort_c3vd.py   # correction fisheye de C3VD
python scripts/01_make_pairs.py        # -> data/pairs/*.csv
python scripts/02_run_matchers.py      # matching (GPU, lourd, mis en cache)
python scripts/03_estimate.py          # -> results/poses.csv
python scripts/04_metrics.py           # -> results/tables/
python scripts/05_figures.py           # -> results/figures/ (option --lang en)
python scripts/06_failures.py          # galerie des échecs
```

Les figures ne sont pas versionnées : `05` et `06` les refont sans GPU. Les contrôles (convention de pose,
correction fisheye, précision de la vérité terrain, reproductibilité) sont dans `scripts/checks/`, et la
façon de lire chaque figure est expliquée dans `results/README.md`.

## Organisation du dépôt

- `src/posebench/` : code réutilisable (géométrie, chargeurs de données, matchers, estimation, métriques).
- `scripts/` : étapes numérotées, à lancer dans l'ordre.
- `tests/` : tests pytest.
- `configs/default.yaml` : tous les réglages.
- `docs/` : plan du projet, plan du code, plan de l'oral.
- `NOTES.md` : journal de bord (décisions, problèmes ouverts).

## Usage de l'IA

Le code a été écrit avec Claude Code (Anthropic), en mode agentique. L'étudiant a fixé les objectifs,
pris les décisions scientifiques et vérifié les résultats.
