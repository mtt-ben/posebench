# Que contient `results/` ?

Aide-mémoire : ce qu'est chaque fichier, comment le lire, comment le refaire.
Mis à jour le 11 novembre 2026 (étape 5 : runs complets).

| Dossier | Contenu | Versionné sur git ? |
|---|---|---|
| `figures/checks/` | Figures de **contrôle** (vérifier que le code et les données sont justes). Pas des résultats du projet. | Non : on les refait avec les commandes ci-dessous |
| `matches/` | Matches sauvegardés : un dossier par méthode + empreinte des réglages (`settings.json` dedans) | Non (trop lourd) |
| `figures/` (hors `checks/`) | Figures du projet (paires, AUC, écart de domaine, galerie...) | Non (5 déc) : on les refait sans GPU avec les commandes ci-dessous |
| `poses.csv`, `tables/` | Résultats du benchmark : **run complet du 11 nov, 450 paires par dataset x 4 méthodes** (3600 lignes), config figée. `tables/c3vd_gt_precision.csv` = contrôle de la vérité terrain C3VD (voir en bas) | Oui |

---

## Contrôles C3VD (étape 2b), vidéo `trans_t2_a`

### Pour tout refaire

```bash
conda activate posebench
python scripts/01b_undistort_c3vd.py      # images corrigées -> data/processed/c3vd/ (une seule fois)
python scripts/checks/c3vd_check.py       # images avant/après + lignes épipolaires + chiffres dans le terminal
python scripts/checks/c3vd_error_plots.py # les 4 graphiques c3vd_errors_*.png (~1 min)
```

### Vocabulaire

- **Convention de pose** : façon de calculer le déplacement entre deux caméras à partir de leurs
  poses `T1`, `T2` (lues dans `pose.txt`). La bonne est `inv(T2) @ T1` ; l'autre, `inv(T1) @ T2`, est
  le piège classique (elle donne le déplacement à l'envers).
- **Paire (i, i+5)** : image numéro i et image numéro i+5 de la vidéo. On ne prend que i entre 5 et 62
  car c'est là que la caméra bouge (après l'image 67 elle est à l'arrêt).
- **Test de Lowe (0,8 / 0,7 / 0,6)** : filtre de SIFT. On garde un match seulement s'il est nettement
  meilleur que le 2e candidat. Plus le chiffre est **petit**, plus le filtre est **sévère** : moins de
  matches, mais moins de faux. Le benchmark utilise 0,8 (`configs/default.yaml`).
- **Échelle log** (axe horizontal des histogrammes) : chaque graduation multiplie par 10
  (0,1 - 1 - 10 - 100 - 1000 px). Ça permet de voir à la fois les erreurs de 1 px et celles de 500 px.

### Images à regarder à l'œil

| Fichier | Ce qu'on voit | Ce qui doit être vrai |
|---|---|---|
| `c3vd_undistort_0010.png`, `_0035.png`, `_0060.png` | À gauche l'image brute (fisheye, coins noirs), à droite l'image corrigée (pinhole 1024 x 1024, 90° de champ) | Plus de coins noirs ; mêmes plis ; bords un peu étirés (normal) |
| `c3vd_epipolar_0020_0030.png`, `_0045_0055.png` | Cercles de couleur = un point dans l'image 1 et son correspondant SIFT dans l'image 2 ; trait = ligne épipolaire calculée avec la vraie pose | Chaque cercle de droite est sur le trait de même couleur. **Attention** : seuls les matches à < 5 px de leur ligne sont dessinés, donc la figure seule ne prouve rien ; ce sont les chiffres de `c3vd_errors_epipolar.png` qui comptent |

Les lignes épipolaires se croisent toutes au milieu de l'image : la caméra recule dans le côlon (mouvement le long de l'axe de visée).

### Les 4 graphiques d'erreurs

**1. `c3vd_errors_transfer.png` : quelle convention est la bonne ?**
- *Calcul* : pour chaque match SIFT, on prend le point de l'image 1, on le place en 3D grâce à la carte
  de profondeur de C3VD, on le déplace avec la vraie pose, on le reprojette dans l'image 2. On mesure la
  distance (en pixels) entre là où il tombe et le point que SIFT a trouvé.
- *Lecture* : bleu = bonne convention, orange = mauvaise. Trait pointillé = 3 px.
- *Résultat* : bleu a une bosse à **2-7 px** (médiane 14,8 px, 18 % < 3 px) ; orange n'a **aucun** point
  sous 5 px (médiane 91,9 px). => `inv(T2) @ T1` est la bonne convention.
- La grande barre tout à droite regroupe toutes les erreurs >= 1000 px (faux matches très loin).

**2. `c3vd_errors_lowe.png` : d'où viennent les grosses erreurs en bleu ?**
- *Lecture* : bonne convention seulement, avec un test de Lowe de plus en plus sévère (gauche -> droite).
- *Résultat* : deux bosses. Celle de gauche (2-7 px) = bons matches ; celle de droite (> 20 px) = faux
  matches SIFT. Plus le filtre est sévère, plus la bosse de droite disparaît (médiane 14,8 -> 6,1 -> 4,8 px).
  => les grosses erreurs viennent de SIFT, pas de la vérité terrain.
- *Question ouverte* : même les bons matches sont à 2-7 px, pas à < 1 px. Est-ce la précision de la
  vérité terrain C3VD, de la profondeur, ou de SIFT ? Inconnu. Si c'est la vérité terrain, l'AUC@5° sera
  un peu bruitée sur C3VD (à dire dans le rapport).

**3. `c3vd_errors_pose.png` : SIFT arrive-t-il à retrouver la pose ?**
- *Calcul* : SIFT + `estimate.py` (RANSAC + matrice essentielle) sur les images corrigées, comparé à la
  vraie pose, pour les 20 paires. En haut l'erreur de rotation, en bas l'erreur de direction de translation.
  Petits chiffres sous les barres = nombre d'inliers RANSAC (matches gardés).
- *Résultat* : rotation médiane 3,4° ; translation médiane **24,2°**. Beaucoup de paires ratées
  (30-45°), quelques réussies (< 5°). Seulement 7 à 28 inliers par paire : SIFT trouve très peu de bons
  matches sur ces images peu texturées.
- C'est un **avant-goût** du benchmark (SIFT est faible sur l'endoscopie), pas encore un résultat :
  20 paires seulement, une seule vidéo.
- Ce test ne permettait **pas** de trancher la convention (24,2° vs 24,1°) : la caméra tourne très peu,
  donc les deux conventions ne diffèrent que par le signe de la translation, que notre métrique ignore.

**4. `c3vd_errors_epipolar.png` : les matches sont-ils sur leurs lignes épipolaires ?**
- *Calcul* : pour les 2 paires dessinées, distance de chaque point SIFT de l'image 2 à la ligne
  épipolaire de son correspondant (calculée avec la vraie pose). Pointillé = 2 px.
- *Résultat* : paire (20, 30) : médiane 9,4 px, 24 % < 2 px ; paire (45, 55) : 2,5 px, 40 % < 2 px.
  Peu de matches (34 et 10), donc histogrammes peu remplis ; même message que le graphique 2 : une partie
  des matches est sur la ligne, le reste = faux matches.

### En une phrase

La correction de distorsion et la convention `inv(T2) @ T1` sont validées ; SIFT est faible sur C3VD ;
la précision de la vérité terrain C3VD (quelques pixels ?) reste à garder en tête.

---

## Paires de test (étape 3) et contrôle ETH3D

### Pour tout refaire

```bash
conda activate posebench
python scripts/01b_undistort_c3vd.py   # images C3VD corrigées (si pas déjà fait)
python scripts/checks/eth3d_check.py   # reprojection des points 3D ETH3D -> eth3d_reprojection_*.png
python scripts/01_make_pairs.py        # data/pairs/eth3d.csv, c3vd.csv + figures ci-dessous (~20 s)
```

### Vocabulaire

- **Angle de visée** (ETH3D) : angle entre les directions dans lesquelles regardent les deux caméras.
  C'est lui qui fixe le niveau : facile 5-10°, moyen 10-20°, difficile 20-30°.
- **Distance parcourue** (C3VD) : déplacement de la caméra entre les deux images, en mm. Niveau : facile
  1-3 mm, moyen 3-6 mm, difficile 6-12 mm.
- **Rotation** : angle total dont la caméra a tourné (inclut la rotation autour de l'axe de visée).
- **Recouvrement** : part de la scène vue par les deux images. ETH3D : part des points 3D COLMAP communs ;
  C3VD : calculé avec la carte de profondeur. Les deux mesures ne se comparent pas directement.
- **Image clé** (C3VD) : on saute les images où la caméra n'a presque pas bougé (sinon doublons).

### Figures

| Fichier | Ce qu'on voit | Ce qui doit être vrai |
|---|---|---|
| `checks/eth3d_reprojection_courtyard.png`, `_office.png` | À droite, les points 3D de COLMAP reprojetés dans l'image réduite à 1024 px avec K réduit (couleur = profondeur) | Les points tombent sur des détails (briques, fenêtres, objets), pas à côté. Chiffres : écart médian 0,12 et 0,19 px |
| `pairs_histograms.png` | En haut, la mesure qui fixe le niveau ; en bas, la rotation réelle des paires. Couleurs : clair = facile, foncé = difficile | En haut, les 3 couleurs ne se chevauchent pas ; ETH3D bas : rien au-dessus de 40° |
| `checks/pairs_<dataset>_<niveau>.png` | 10 paires tirées au hasard par niveau, avec leurs chiffres (vue, rot, dist, recouv) | Les deux images montrent la même zone ; la difficulté augmente avec le niveau |

### À retenir

- C3VD tourne très peu (rotation médiane 2 à 6° selon le niveau, contre 8 à 25° sur ETH3D) : la difficulté
  C3VD vient surtout de l'avancée dans le côlon. Les niveaux des deux datasets ne sont pas équivalents.
- ETH3D : l'angle de visée ne dit pas tout (une paire « facile » à 8° peut avoir un grand déplacement et
  peu de recouvrement).

---

## Matchers (étape 4) : contrôles et premier tableau

### Pour tout refaire

```bash
conda activate posebench
python scripts/checks/matchers_check.py          # contrôle des 4 méthodes + dessins (~1 min ; télécharge les poids la 1re fois)
python scripts/02_run_matchers.py --per-level 5  # matches en cache (relancer = instantané)
python scripts/03_estimate.py --per-level 5      # -> results/poses.csv
python scripts/04_metrics.py                     # -> results/tables/metrics.csv et domain_gap.csv
```

### Vocabulaire

- **Test de convention** : on déforme une image par une transformation connue (rotation + réduction, ou
  réduction de moitié) ; chaque match devrait tomber là où la transformation envoie le point. « Décalage
  médian » = erreur systématique ; elle révélerait une mauvaise façon de compter les pixels.
- **Compatible avec la vraie pose** : le point de l'image 2 est à moins de 3 px de la ligne épipolaire
  calculée avec la vérité terrain (vert sur les dessins, rouge sinon).
- **Temps** : matching seul (sans lecture des images), après que le GPU a fini. **Mémoire GPU** : pic
  pendant le matching d'une paire.
- **Écart de domaine** : AUC@10 C3VD − AUC@10 ETH3D, en points de % (négatif = la méthode perd en endoscopie).

### Figures

| Fichier | Ce qu'on voit | Ce qui doit être vrai |
|---|---|---|
| `checks/matches_<méthode>_<dataset>.png` | 300 matches tirés au hasard sur une paire de niveau moyen ; vert = compatible avec la vraie pose, rouge = non | ETH3D : presque tout vert. C3VD : ~40-50 % de vert pour toutes les méthodes, alors que les rouges ont souvent l'air justes : signe probable d'une vérité terrain C3VD précise à quelques px seulement (à vérifier, voir `NOTES.md`) |

### À retenir (ancien essai sur 5 paires par niveau, remplacé par l'étape 5 ci-dessous)

- ETH3D : RoMa > SuperPoint+LightGlue ≈ LoFTR > SIFT, l'ordre attendu.
- C3VD : les 3 méthodes profondes restent autour de 74-77 % d'AUC@10 ; SIFT tombe à 27 %.
- Petits décalages sous-pixel dans LoFTR, SuperPoint et SIFT (≤ 0,5 px) : non corrigés, effet ≤ 0,08° sur la pose.

---

## Étape 5 : runs complets (11 nov)

### Pour tout refaire

```bash
python scripts/02_run_matchers.py                  # matching des 2 x 450 paires (~30 min sur GPU ; reprend où il s'est arrêté)
python scripts/03_estimate.py                      # -> results/poses.csv (3600 lignes, ~5 min)
python scripts/04_metrics.py                       # -> results/tables/metrics.csv et domain_gap.csv
python scripts/checks/c3vd_gt_precision.py         # précision de la vérité terrain C3VD -> tables/c3vd_gt_precision.csv
python scripts/checks/reproducibility_check.py     # recalcule quelques paires et compare au cache
```

### Résultat principal (AUC@10 en %, 450 paires par dataset, aucun échec de pose)

| Méthode | ETH3D | C3VD | Écart de domaine |
|---|---|---|---|
| RoMa | 98,4 | 74,0 | −24,4 |
| LoFTR | 96,1 | 71,6 | −24,5 |
| SuperPoint+LightGlue | 94,9 | 67,2 | −27,7 |
| SIFT | 84,3 | 34,5 | −49,8 |

### Comment lire `c3vd_gt_precision.csv`

- *Calcul* : avec les matches RoMa et la carte de profondeur de l'image 1, on recalcule la pose de la
  caméra 2 (« PnP ») sans utiliser sa vérité terrain, puis on compare à la vérité terrain.
- `transfer_gt_px` / `transfer_swapped_px` : erreur de transfert avec la bonne convention / l'autre
  (bonne convention meilleure sur 450 / 450 paires).
- `pnp_vs_gt_R_deg`, `pnp_vs_gt_t_deg`, `pnp_vs_gt_pos_mm` : désaccord entre la vérité terrain et les
  images. Médianes : **0,23°** en rotation, **2,3°** en direction de translation, **0,36 mm** en position.
- *Conséquence* : sur C3VD, une erreur de ~2° est le plancher de la vérité terrain ; l'AUC@5° y mesure
  surtout ce bruit, et les paires « faciles » (petit déplacement) sont les plus touchées.

---

## Étape 6 : tableau final, figures, galerie d'échecs (19 nov)

### Pour tout refaire (rapide, aucun réseau relancé)

```bash
conda activate posebench
python scripts/04_metrics.py    # tables/ : metrics.csv, final_table.csv/.tex, domain_gap.csv/.tex
python scripts/05_figures.py    # les 4 figures ci-dessous
python scripts/06_failures.py   # c3vd_failures.png + tables/c3vd_failures.csv
```

Couleurs, ordre et noms des méthodes : section `figures` de `configs/default.yaml` (mêmes partout).

### Tables

| Fichier | Contenu |
|---|---|
| `tables/final_table.csv` / `.tex` | Tableau final : dataset x niveau (facile, moyen, difficile, tous) x méthode ; AUC@5/10/20 (%), erreur de pose médiane (°), échecs (%), matches et inliers médians, temps médian (s). En LaTeX : paquet `booktabs`, meilleure AUC de chaque bloc en gras |
| `tables/domain_gap.csv` / `.tex` | AUC@10 ETH3D, AUC@10 C3VD et leur différence, par méthode |
| `tables/c3vd_failures.csv` | Les 12 paires de la galerie, avec les erreurs des 4 méthodes |

### Figures (non versionnées, à refaire avec 05 et 06)

| Fichier | Comment la lire |
|---|---|
| `auc_curves.png` | Pour chaque erreur tolérée x (axe horizontal), la part des paires dont l'erreur de pose est sous x. Plus la courbe monte vite, mieux c'est. L'AUC@10 (entre parenthèses) = aire sous la courbe de 0 à 10°, divisée par 10. Sur C3VD, **trait gris pointillé = désaccord entre la vérité terrain et une pose PnP indépendante** : ordre de grandeur du bruit de la vérité terrain. RoMa et LoFTR collent à cette courbe, donc à C3VD on ne peut pas mesurer mieux qu'eux |
| `auc_curves_eth3d.png`, `auc_curves_c3vd.png` | Les deux panneaux de `auc_curves.png` en images séparées (une slide par dataset), même échelle verticale |
| `domain_gap.png` | Perte d'AUC@10 entre ETH3D et C3VD, par méthode. SIFT perd 2 fois plus que les méthodes profondes |
| `auc_by_level.png` | AUC@10 par niveau. ETH3D : presque plat pour les méthodes profondes (dataset saturé). C3VD : les paires « faciles » (1-3 mm) ont les **moins bons** scores : voir la figure suivante |
| `c3vd_error_vs_baseline.png` | Erreur de direction de t en fonction de la distance parcourue. Trait gris = l'erreur que produirait à elle seule une erreur de position de 0,36 mm (écart médian vérité terrain / PnP). Les méthodes profondes suivent cette courbe : sur les petits déplacements, l'erreur vient surtout de la vérité terrain. SIFT est au-dessus partout |
| `c3vd_robustness.png` | AUC@10 C3VD par méthode sur 3 ensembles de paires : toutes, sans les paires à plus de 100 images d'écart, sans la vidéo `trans_t2_c` (`scripts/checks/c3vd_drift_check.py`, à lancer avant `05_figures.py`). Le classement ne change pas et SIFT reste loin ; sans `trans_t2_c`, les 3 méthodes profondes sont presque à égalité |
| `c3vd_failures.png` | Galerie de 12 échecs (erreur > 10°). À gauche, « SIFT seul rate » (153 paires sur 450) : 20 à 43 matches, beaucoup de faux. À droite, « toutes les méthodes ratent » (15 paires, toutes dans `trans_t2_c`, niveau facile) : les matches RoMa sont visuellement justes et cohérents (> 1500 inliers sur 2048), mais en désaccord avec la vérité terrain (vert = d'accord avec elle). Ces paires associent le début et la fin de la vidéo (plus de 100 images d'écart) et ~1 mm de déplacement |

### Version anglaise (kit des slides en anglais, 21 nov)

**Fichiers anglais supprimés le 5 déc** (figures, tableaux, kit, `docs/oral_en.md`) ; l'option `--lang en`
reste dans le code et les recrée avec les commandes ci-dessous (sauf `oral_en.md`).

Mêmes figures et tableaux avec des textes en anglais (mêmes chiffres, point décimal), dans des
sous-dossiers `en/` : `results/figures/en/`, `results/tables/en/`, `results/figures/checks/en/`.
Commandes, dans l'ordre, puis le kit `results/slides_kit_en.zip` (tout en anglais, avec `README.txt`) :

```bash
python scripts/01_make_pairs.py --plot-only --lang en   # histogramme seul, ne refait pas les paires
python scripts/04_metrics.py --lang en                  # final_table, domain_gap.tex
python scripts/checks/c3vd_drift_check.py --lang en
python scripts/05_figures.py --lang en
python scripts/06_failures.py --lang en
python scripts/checks/matchers_check.py --lang en       # relance les 4 réseaux sur 2 paires (GPU, ~1 min)
python scripts/checks/c3vd_check.py --lang en           # seulement les images avant / après
python scripts/07_slides_kit.py --lang en
```
