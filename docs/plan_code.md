# Plan du code : matching et pose relative (naturel vs endoscopique)

> Version pour Claude Code, à placer dans `docs/plan_code.md`. Dernière mise à jour : 11 novembre 2026.
> Contexte scientifique et décisions : `docs/plan_projet.md`.

## 1. Vue d'ensemble

Le code doit sortir un seul tableau final : pour chaque méthode, chaque dataset et chaque niveau de difficulté, l'AUC de pose @5°/10°/20°, l'erreur médiane, le taux d'échec, le nombre de matches et le temps par paire, plus l'écart de domaine (AUC@10 médical moins AUC@10 ETH3D). Tout le reste (graphiques, galerie d'échecs) est fabriqué à partir de ce tableau.

**Où le code tourne.** Claude Code s'exécute dans le terminal de la machine de l'utilisateur, là où vivent les datasets (`data/raw/`). Il peut donc lancer lui-même les scripts, y compris les matchers sur GPU si la machine en a un. Machine exacte (PC avec GPU, serveur de l'université ou autre) : à confirmer à l'étape 0 avec `scripts/00_check_env.py`. S'il n'y a pas de GPU local : développer et tester localement sur CPU avec peu de paires, puis lancer les runs complets sur Google Colab ou un serveur, en passant par le dépôt GitHub.

Les téléchargements lourds (C3VD sur Google Drive, ETH3D) sont faits à la main par l'utilisateur.

Règle d'or du projet : **le même code, les mêmes réglages pour toutes les méthodes**. Seule l'étape « matcher » change. C'est ce qui rend la comparaison honnête et défendable à l'oral.

## 2. Principes de travail en mode agentique

L'utilisateur joue le rôle de **chef de projet + relecteur** : il fixe l'objectif, définit quand c'est fini, vérifie le résultat et prend les décisions scientifiques. Claude écrit, exécute, lit les erreurs et corrige.

1. **Une étape à la fois, avec un critère de fin.** Chaque session correspond à une étape de la section 9 et se termine quand son critère « fini quand » est rempli.
2. **Tester avant les vraies données.** On valide la géométrie sur des scènes synthétiques (points 3D inventés, deux caméras de pose connue). Si le pipeline ne retrouve pas une pose qu'on a nous-mêmes fabriquée, inutile d'aller plus loin.
3. **Petit d'abord, gros ensuite.** 5 paires, puis 50, puis tout.
4. **Git comme filet de sécurité.** Chaque étape qui marche fait l'objet d'un commit avec un message clair.
5. **Mémoire entre sessions.** `CLAUDE.md` (lu automatiquement au démarrage), ce plan, `docs/plan_projet.md` et `NOTES.md` (journal : fait / reste / décisions / problèmes ouverts), mis à jour en fin de chaque session.
6. **Travailler sur les vraies sorties.** Lire la trace d'erreur complète, trouver la cause avant de corriger.
7. **Mettre en cache les calculs lourds.** Les matches sont sauvegardés sur disque une fois pour toutes ; changer un réglage RANSAC ou une métrique ne relance pas les réseaux de neurones.
8. **Les décisions dans un seul fichier de config.** Taille d'image, nombre de matches, seuil RANSAC : tout est dans `configs/default.yaml`, jamais en dur dans le code.
9. **Expliquer.** L'utilisateur doit défendre le projet à l'oral : expliquer simplement chaque module, et toujours dire ce qui a été **testé** et ce qui ne l'a pas été.
10. **Se méfier des résultats surprenants.** SIFT meilleur que RoMa partout, AUC à 0 : c'est plus souvent un bug qu'une découverte. Revenir aux vérifications de la section 7.

**À vérifier :** la politique du cours sur l'usage de l'IA pour le code ; prévoir une phrase dans le rapport qui décrit comment Claude a été utilisé.

## 3. Structure du dépôt

Un dossier par rôle : le code réutilisable dans `src/`, les étapes numérotées dans `scripts/` (on les lance dans l'ordre), les tests dans `tests/`. Les données et résultats lourds ne vont pas sur GitHub.

```text
posebench/
├── CLAUDE.md              mémoire du projet pour Claude Code
├── README.md              comment installer et lancer
├── NOTES.md               journal : fait / à faire / décisions
├── environment.yml        versions exactes des paquets
├── docs/
│   ├── plan_projet.md     contexte scientifique et décisions
│   └── plan_code.md       ce fichier
├── configs/default.yaml   TOUS les réglages communs
├── src/posebench/
│   ├── geometry.py        pose relative, erreurs en degrés, mise à l'échelle de K
│   ├── datasets/
│   │   ├── eth3d.py       lecture COLMAP (cameras.txt, images.txt)
│   │   ├── c3vd.py        lecture pose.txt + images
│   │   ├── c3vd_undistort.py  modèle omnidirectionnel → images pinhole + K
│   │   └── endoslam.py    (optionnel)
│   ├── pairs.py           sélection des paires par difficulté
│   ├── matchers/
│   │   ├── base.py        interface commune : match(img1, img2) → points
│   │   ├── sift.py
│   │   ├── sp_lightglue.py
│   │   ├── loftr.py
│   │   └── roma.py
│   ├── estimate.py        matrice essentielle + RANSAC + recoverPose
│   ├── metrics.py         AUC, médiane, taux d'échec
│   └── cache.py           sauvegarde/lecture des matches (.npz)
├── scripts/
│   ├── 00_check_env.py    GPU ? paquets ? poids téléchargés ?
│   ├── 01_make_pairs.py   → data/pairs/*.csv
│   ├── 02_run_matchers.py → results/matches/  (lourd, GPU)
│   ├── 03_estimate.py     → results/poses.csv  (rapide, CPU)
│   ├── 04_metrics.py      → results/tables/
│   ├── 05_figures.py      → results/figures/
│   └── 06_failures.py     → galerie des paires ratées
├── tests/                 tests automatiques (pytest)
├── data/                  (non versionné) raw/ + processed/ + pairs/
└── results/               (non versionné sauf README.md, poses.csv et tables/)
```

La séparation 02 / 03 est volontaire : l'étape GPU (matching) tourne une seule fois, l'étape CPU (pose + métriques) peut être relancée autant de fois qu'on veut.

## 4. Modules un par un

Chaque module a une seule responsabilité et un test qui prouve qu'il marche. Les deux modules les plus risqués sont `geometry.py` (une erreur de convention fausse tous les résultats sans faire planter le code) et `c3vd_undistort.py` (la calibration omnidirectionnelle).

| Module | Rôle | Entrée → sortie | Point délicat | Test |
| --- | --- | --- | --- | --- |
| `geometry.py` | Pose relative de vérité terrain ; erreurs en degrés | deux poses → R, t ; (R, t) estimé vs vrai → 2 angles | Monde→caméra (ETH3D) vs caméra→monde (C3VD) ; t défini au signe près | Scène synthétique : erreur < 0,01° |
| `datasets/eth3d.py` | Lire images, K, poses COLMAP | dossier scène → liste d'images avec K, R, t | Quaternion COLMAP (w, x, y, z) ; réduire K avec l'image | Reprojeter les points 3D de COLMAP sur 2 images et regarder |
| `datasets/c3vd.py` | Lire `pose.txt` et les images couleur | dossier vidéo → liste d'images avec pose 4x4 | Format exact du fichier à confirmer au téléchargement | Nombre de poses = nombre d'images |
| `c3vd_undistort.py` | Corriger la distorsion fisheye, produire un K pinhole | image brute + paramètres → image corrigée + K | Modèle omnidirectionnel (probablement de type Scaramuzza, à vérifier) ; choix du champ de vue conservé | Paires faciles : SIFT doit donner une erreur faible ; inspection visuelle |
| `pairs.py` | Fabriquer les paires par difficulté | images + poses → CSV (img1, img2, niveau) | ETH3D : angle de vue 5–30°, recouvrement, rotation ≤ 40°, équilibre entre scènes ; C3VD : distance parcourue 1–12 mm entre images clés, recouvrement par la profondeur (pas d'écart k fixe, décision du 28 oct) ; graine fixe | Histogramme des angles par niveau |
| `matchers/*.py` | Une classe par méthode, même interface | 2 images → points (N×2, N×2) + scores | Même taille d'image, même plafond de matches ; RoMa : sous-échantillonnage | Même paire, 4 méthodes, dessin des matches |
| `cache.py` | Ne jamais recalculer un matching | clé (méthode, paire) → fichier `.npz` | Inclure les réglages dans la clé pour éviter les vieux résultats | Relancer = instantané |
| `estimate.py` | Matrice essentielle + RANSAC + `recoverPose` | points + K → R, t, nb inliers, ou échec | Normaliser les points par K ; moins de 5 matches = échec | Données synthétiques + bruit + 30 % de faux matches |
| `metrics.py` | AUC, médiane, taux d'échec, écart de domaine | `poses.csv` → tableaux | Une paire ratée compte comme erreur maximale (180°), pas « ignorée » | Cas fabriqués à la main dont on connaît l'AUC |
| `05_figures.py`, `06_failures.py` | Courbes, barres, galerie | tableaux + caches → PNG | Mêmes couleurs par méthode partout (rapport et slides) | Relecture visuelle |

## 5. Configuration commune

Tous les réglages tiennent dans un seul fichier, identique pour les quatre méthodes. Les valeurs ci-dessous sont des **points de départ raisonnables, pas encore testés** ; on les fige après les premiers essais sur 50 paires, et on ne les touche plus ensuite.

```yaml
seed: 0
image:
  long_side: 1024          # on réduit l'image ET K du même facteur
matching:
  max_matches: 2048        # plafond identique pour tous
  sift_ratio: 0.8          # test de Lowe pour SIFT
  loftr_weights: outdoor   # même jeu de poids sur les 2 datasets
  roma_weights: outdoor
ransac:
  method: USAC_MAGSAC
  threshold_px: 1.0
  confidence: 0.99999
  max_iters: 10000
failure:
  min_matches: 5           # en dessous : échec
  error_if_failed: 180     # degrés
pairs:
  per_level: 150           # x 3 niveaux = 450 paires par dataset
  eth3d:                   # (version du 11 nov ; la référence est configs/default.yaml)
    view_angle_bins: [[5,10],[10,20],[20,30]]
    min_covisible_points: 100
    min_overlap: 0.05
    max_rotation_deg: 40
    balance_scenes: true
  c3vd:
    distance_bins_mm: [[1,3],[3,6],[6,12]]   # remplace l'ancien écart k = 5/15/30
    keyframe_min_mm: 0.25
    keyframe_min_deg: 0.5
    min_overlap: 0.3
    balance_scenes: false
metrics:
  auc_thresholds: [5, 10, 20]
```

Deux choix à justifier dans le rapport :

- **Poids « outdoor » ou « indoor »** pour LoFTR et RoMa : il faut prendre le même partout, sinon on ne compare plus seulement le domaine des images. La version « outdoor » est le choix habituel sur ETH3D ; on la garde aussi pour l'endoscopie, ce qui est justement la question posée.
- **Seuil RANSAC en pixels** : il dépend de la taille d'image, d'où l'importance de fixer `long_side` avant tout.

## 6. Ordre de travail et calendrier

Objectif : résultats complets vers le 15 novembre, slides prêtes vers le 23 novembre pour l'oral du **25 novembre** (slides en PDF sur Moodle avant 9 h ce jour-là), rapport remis au plus tard le 8 décembre. Les étapes 2 et 3 se chevauchent : pendant que les téléchargements tournent, on avance sur l'autre dataset.

| Étape | Contenu | Dates prévues | Fini quand |
| --- | --- | --- | --- |
| 0 | Mise en place : dépôt, environnement, config, `00_check_env.py` | 22 → 25 oct (en retard) | Le script confirme le GPU, les 4 paquets et le téléchargement des poids |
| 1 | Géométrie + tests : `geometry.py`, `estimate.py`, `metrics.py`, test synthétique | 23 → 27 oct | Tous les tests passent, sans aucune donnée réelle |
| 2 | C3VD + distorsion : chargeur, correction fisheye, K pinhole | 26 oct → 4 nov | Convention `inv(T2) @ T1` validée avec SIFT ; lignes épipolaires bonnes |
| 3 | ETH3D + paires : chargeur COLMAP, réduction des images et de K, `pairs.py` | 28 oct → 4 nov | CSV de paires créés ; 10 paires par niveau vérifiées à l'œil |
| 4 | Matchers + cache : les 4 classes, même interface | 2 → 9 nov | Les 4 méthodes tournent de bout en bout sur 5 paires par dataset |
| 5 | Runs complets : toutes les paires, toutes les méthodes | 8 → 15 nov | `results/poses.csv` complet ; réglages figés |
| 6 | Figures + analyse des échecs (EndoSLAM si temps) | 13 → 20 nov | Le résultat se raconte en 3 figures |
| — | Slides prêtes (oral le 25 nov, PDF sur Moodle avant 9 h) | 23 nov | — |
| 7 | Rapport (15 pages max, références comprises) | 20 nov → 6 déc | PDF remis, au plus tard le 8 décembre |

## 7. Vérifications de bon sens

Un bug de géométrie ne fait pas planter le programme : il donne juste de mauvais chiffres. Ces contrôles servent à l'attraper, et plusieurs d'entre eux font de bonnes figures pour le rapport.

- [ ] **Test synthétique** : on invente 500 points 3D et deux caméras de pose connue, on projette, on lance `estimate.py`. Erreur attendue quasi nulle sans bruit, faible avec 1 px de bruit et 30 % de faux matches.
- [ ] **Convention C3VD** : sur 20 paires faciles, SIFT doit donner une petite erreur avec `inv(T2) @ T1` et une grande avec `inv(T1) @ T2`. C'est le test qui tranche la question de convention avec les vraies données.
- [ ] **Échelle de K sur ETH3D** : reprojeter les points 3D de COLMAP dans une image réduite ; ils doivent tomber sur les bons détails.
- [ ] **Lignes épipolaires** : avec la vraie pose, dessiner les lignes épipolaires sur une paire ; un point dans l'image 1 doit avoir son correspondant sur la ligne de l'image 2. Valide K et la pose d'un coup.
- [ ] **Correction de distorsion C3VD** : comparer image brute et corrigée côte à côte ; vérifier que le K calculé donne de bonnes lignes épipolaires.
- [ ] **Baseline aléatoire** : des matches tirés au hasard doivent donner une AUC proche de 0. Si ce n'est pas le cas, la métrique est fausse.
- [ ] **Ordre attendu sur ETH3D** : les méthodes profondes devraient battre SIFT sur les paires difficiles (c'est connu dans la littérature). Un ordre inversé = suspicion de bug avant toute interprétation.
- [ ] **Reproductibilité** : relancer avec la même graine doit donner les mêmes chiffres (RANSAC est aléatoire).

## 8. Risques et plans B

Le plus gros risque est la calibration omnidirectionnelle de C3VD : c'est pour ça qu'elle passe en premier. Si elle bloque plus d'une semaine, on bascule sur un plan B plutôt que de perdre le calendrier.

| Risque | Signe d'alerte | Plan B |
| --- | --- | --- |
| Calibration C3VD trop difficile | Après 1 semaine, lignes épipolaires toujours fausses | Code du dépôt `DurrLab/C3VD` (non consulté), module `cv2.omnidir` d'OpenCV-contrib, ou recadrer le centre de l'image où la distorsion est faible |
| ETH3D ne se télécharge pas | Toujours `ERR_EMPTY_RESPONSE` sur un autre réseau | MegaDepth-1500, en signalant que LoFTR, LightGlue et RoMa y ont été entraînés |
| Pas de GPU suffisant | RoMa > 10 s par paire ou mémoire saturée | Google Colab ; sinon réduire la résolution de RoMa ou le nombre de paires (le dire dans le rapport) |
| Un paquet ne s'installe pas | Conflit de versions PyTorch / Kornia | Environnement séparé par méthode, ou versions figées dans `environment.yml` |
| Résultats incohérents | SIFT meilleur partout, AUC proche de 0 | Revenir aux vérifications de la section 7 avant d'interpréter |
| Manque de temps | Matching complet pas fini le 14 novembre | Abandonner EndoSLAM et l'analyse des reflets ; garder 2 datasets x 4 méthodes |
| Usage de l'IA non autorisé | Réponse négative de l'instructeur | Mode tuteur : Claude explique et relit, l'utilisateur écrit le code |

## 9. Étapes et prompts pour Claude Code

Le projet se fait en 11 sessions Claude Code, une par étape, chacune lancée par un prompt prêt à copier ci-dessous.

### Routine à chaque session

- **Ouvrir** un terminal dans le dossier du dépôt et taper `claude`. Claude Code lit automatiquement `CLAUDE.md` (créé à l'étape 0).
- **Repartir à zéro entre deux étapes** avec `/clear` : la conversation précédente est oubliée, mais `CLAUDE.md` et `NOTES.md` gardent l'essentiel. Si une session devient très longue, `/compact` la résume.
- **Mode plan** (Maj+Tab) pour les étapes marquées « Plan d'abord » : Claude lit et propose un plan sans rien modifier. Relire, corriger, puis repasser en mode normal pour exécuter.
- **Lire ce qu'il demande d'exécuter.** Accepter les tests et les scripts du projet ; refuser et demander pourquoi en cas de suppression de fichiers dans `data/`.
- **Annuler** : `/rewind` (ou Échap deux fois) revient en arrière dans la session ; `git` revient à n'importe quelle étape validée.
- **Téléchargements lourds** (C3VD, ETH3D) : à lancer à la main dans un autre terminal ou dans le navigateur.
- **Terminer** chaque session par le prompt « Fin de session ».

### Avant l'étape 0 (5 min, à la main)

1. Installer Claude Code (documentation : https://docs.claude.com/en/docs/claude-code/overview) et Git ; créer un compte GitHub si besoin.
2. Créer un dossier vide `posebench/` et un sous-dossier `docs/`.
3. Y copier `plan_projet.md` et `plan_code.md`.

### Étape 0 · Mise en place · Plan d'abord

```text
Lis docs/plan_projet.md et docs/plan_code.md : c'est le projet que nous allons coder ensemble.
Je suis étudiant en biomédical, pas ingénieur : explique tes choix simplement, en français.

Tâches :
1. Crée un CLAUDE.md court (< 100 lignes) qui contient : le but du projet en 3 phrases ;
   des imports @docs/plan_projet.md, @docs/plan_code.md et @NOTES.md ; ces règles :
   - réponses en français, simples ; noms de code en anglais, commentaires en français ;
   - tous les réglages dans configs/default.yaml, jamais en dur dans le code ;
   - toute fonction de géométrie a un test pytest ;
   - ne jamais modifier ni supprimer data/raw/ ;
   - toujours dire ce qui a été testé et ce qui ne l'a pas été ;
   - fin de session : commit git + mise à jour de NOTES.md.
2. Crée la structure de la section 3 du plan (fichiers vides avec un docstring), le .gitignore
   (data/, results/matches/), environment.yml, configs/default.yaml (section 5) et NOTES.md.
3. Écris scripts/00_check_env.py : affiche Python, PyTorch, CUDA/GPU et mémoire,
   et vérifie que opencv, kornia, lightglue et romatch s'importent.
4. Aide-moi à créer l'environnement et lance 00_check_env.py.

Fini quand : 00_check_env.py tourne et tu m'as résumé ce qui manque. Commence par un plan.
```

*Fini quand* : le script affiche le GPU et les 4 paquets ; premier commit fait ; dépôt poussé sur GitHub.

### Étape 1 · Géométrie, estimation, métriques

```text
Étape 1 du plan (section 6). Écris src/posebench/geometry.py, estimate.py et metrics.py,
puis tests/test_synthetic_pipeline.py :
- on crée 500 points 3D et deux caméras de pose connue, on projette avec un K connu ;
- estimate.py doit retrouver R et la direction de t (erreur < 0,01° sans bruit) ;
- même test avec 1 px de bruit et 30 % de faux matches (erreur < 2°) ;
- metrics.py : teste l'AUC sur de petits exemples calculés à la main ;
- teste les deux conventions de pose (monde→caméra pour ETH3D, caméra→monde pour C3VD).
Réglages RANSAC lus depuis configs/default.yaml.

Fini quand : pytest passe. Ensuite, explique-moi chaque fonction en 2 phrases simples.
```

*Fini quand* : tous les tests passent, sans aucune donnée réelle.

### Étape 2a · Inspection de C3VD · Plan d'abord

Avant : télécharger une seule vidéo (`trans_t2_a`) et `cfhq190l_omnidirectional_params.zip`, les décompresser dans `data/raw/c3vd/`.

```text
Étape 2 : C3VD. J'ai mis une vidéo et le fichier de calibration dans data/raw/c3vd/.
N'écris pas encore de code de projet. Inspecte les fichiers et dis-moi :
- la liste des fichiers, la taille et le format des images couleur ;
- le format exact de pose.txt (nombre de lignes, valeurs par ligne, unités probables) ;
- le contenu de la calibration : quel modèle de caméra c'est, quels paramètres ;
- comment le dépôt GitHub DurrLab/C3VD utilise cette calibration, s'il est accessible.
Puis propose un plan pour corriger la distorsion et calculer un K pinhole.
```

*Fini quand* : résumé clair du format et plan validé ; ces informations sont dans `NOTES.md`.

### Étape 2b · Correction de distorsion et test de convention

```text
On applique le plan validé pour C3VD (voir NOTES.md).
1. Écris datasets/c3vd.py (images + poses 4x4) et datasets/c3vd_undistort.py
   (image brute → image corrigée + K), avec un test.
2. Sauvegarde 3 images avant/après dans results/figures/checks/ pour que je les regarde.
3. Test de convention : 20 paires i, i+5 ; SIFT + estimate.py ; compare l'erreur
   avec inv(T2) @ T1 et avec inv(T1) @ T2. Montre-moi les deux erreurs médianes.
4. Dessine les lignes épipolaires de la vérité terrain sur 2 paires.

Fini quand : la bonne convention donne une erreur nettement plus petite
et les lignes épipolaires passent par les bons points.
```

*Fini quand* : convention confirmée sur données réelles, images vérifiées à l'œil. Si ça bloque plus d'une semaine : plan B de la section 8.

### Étape 3 · ETH3D et sélection des paires

Avant : ETH3D téléchargé et décompressé dans `data/raw/eth3d/` (ou MegaDepth-1500 en plan B). Télécharger aussi les 3 autres vidéos C3VD.

```text
Étape 3. Écris datasets/eth3d.py (lecture COLMAP cameras.txt + images.txt,
quaternion w,x,y,z, monde→caméra) avec réduction de l'image à long_side ET de K.
Test : reprojeter les points de points3D.txt sur 2 images réduites, sauvegarder l'image.
Puis pairs.py et scripts/01_make_pairs.py pour les deux datasets,
selon configs/default.yaml (angles pour ETH3D, distance parcourue pour C3VD, graine fixe).
Sauvegarde un histogramme des angles par niveau et une planche de 10 paires par niveau.

Fini quand : data/pairs/eth3d.csv et data/pairs/c3vd.csv existent
et tu m'as dit combien de paires il y a par niveau.
```

*Fini quand* : les CSV existent et les planches de paires ont été regardées.

### Étape 4a · Pipeline complet avec SIFT seulement

```text
Étape 4a. Avant les réseaux de neurones, fais marcher toute la chaîne avec SIFT :
matchers/base.py (interface commune), matchers/sift.py, cache.py,
scripts 02_run_matchers.py, 03_estimate.py et 04_metrics.py.
- 02 sauvegarde les matches en .npz ; la clé inclut les réglages ; il saute ce qui existe déjà ;
- 03 écrit results/poses.csv (paire, méthode, erreurs, nb matches, nb inliers, temps) ;
- une paire ratée compte 180°.
Lance sur 5 paires par niveau et par dataset, et montre-moi le tableau.

Fini quand : le tableau sort, et relancer 02 est instantané grâce au cache.
```

### Étape 4b · Les 3 matchers profonds

```text
Étape 4b. Ajoute matchers/sp_lightglue.py, loftr.py (Kornia, poids outdoor)
et roma.py (romatch, poids outdoor, sous-échantillonné à max_matches).
Même interface, même taille d'image. Pour chacun : vérifie l'installation,
lance sur 1 paire, sauvegarde un dessin des matches dans results/figures/checks/,
mesure temps et mémoire GPU. Puis les 4 méthodes sur les 5 paires par niveau.
Signale tout ce qui diffère entre méthodes (prétraitement, niveaux de gris, taille).

Fini quand : 04_metrics.py montre les 4 méthodes sur les 2 datasets
et l'ordre sur ETH3D est plausible.
```

*Fini quand* : les 4 méthodes tournent de bout en bout ; les dessins de matches ont été regardés.

### Étape 5 · Runs complets

Avant (ajouté le 11 nov, voir `NOTES.md`, « Reste ») : mesurer la précision de la vérité terrain C3VD
avec les matches RoMa et le transfert par la profondeur, sur les 4 vidéos (valide aussi la convention
`inv(T2) @ T1` sur chaque vidéo) ; vérifier la reproductibilité en forçant le recalcul de quelques paires.

```text
Étape 5. On fige les réglages : relis configs/default.yaml avec moi et
propose les éventuels ajustements à partir des essais sur 50 paires
(lance-les d'abord). Après mon accord, lance 02 sur toutes les paires,
méthode par méthode, en arrière-plan, avec un fichier de log.
Le script doit pouvoir reprendre s'il est interrompu.
Pendant ce temps, estime la durée totale et préviens-moi des erreurs.
```

*Fini quand* : `results/poses.csv` est complet ; la config est figée (commit avec un message clair).

### Étape 6 · Résultats, figures, échecs

```text
Étape 6. Avec results/poses.csv :
- tableau final (AUC@5/10/20, médiane, taux d'échec, matches, temps)
  par dataset × méthode × niveau, en CSV et en LaTeX ;
- écart de domaine (AUC@10 C3VD − AUC@10 ETH3D) par méthode ;
- figures : courbes d'AUC cumulées, barres d'écart de domaine, AUC par niveau ;
  mêmes couleurs par méthode partout, lisibles en slides ;
- galerie de 12 échecs typiques sur C3VD avec les matches dessinés.
Puis résume-moi en 5 phrases ce que les résultats disent de l'hypothèse.
```

*Fini quand* : le résultat se raconte en 3 figures. Si le temps le permet, EndoSLAM, C3VDv2 (additionnel, voir `docs/plan_projet.md` section 6) ou l'analyse des reflets ici.

### Étape 7 · Préparer l'oral

```text
Étape 7. Prépare le contenu de la présentation de 10 minutes : plan de 8 à 10 slides
(titre et message de chaque slide), quelles figures de results/figures/ utiliser,
et les 10 questions probables du jury avec une réponse simple pour chacune.
Écris tout dans docs/oral.md.
```

### Étape 8 · Rapport et nettoyage du dépôt

```text
Étape 8. (1) Vérifie que le README permet de tout reproduire depuis zéro :
liste exacte des commandes, dans l'ordre. (2) Relis tout le code comme un relecteur
critique : bugs possibles, réglages incohérents entre méthodes, code mort.
(3) Écris docs/rapport_methodes.md : brouillon des sections méthode et résultats,
à partir des tableaux, avec des chiffres exacts. Je réécrirai avec mes mots.
```

*Fini quand* : rapport remis au plus tard le 8 décembre, avec une phrase sur l'usage de Claude si le cours le demande.

### Prompts à réutiliser

**Début de session** (à chaque fois) :

```text
Début de session. Lis NOTES.md et la section 9 de docs/plan_code.md.
Dis-moi en 3 lignes : où on en est, ce qui reste ouvert, et quelle étape on attaque maintenant.
Vérifie que les tests passent (pytest) et que git est propre avant de commencer.
```

**Fin de session** (à chaque fois) :

```text
Fin de session : lance les tests, fais un commit avec un message clair,
mets NOTES.md à jour (fait / reste / décisions / problèmes ouverts),
et dis-moi en 3 lignes où on en est par rapport au calendrier.
```

**Quand ça plante :**

```text
Cette commande échoue : [commande]. Voici la sortie complète : [coller].
Trouve la cause avant de corriger, explique-la-moi, puis corrige et relance.
```

**Pour comprendre avant l'oral :**

```text
Explique-moi [fichier] comme à un étudiant en biomédical, sans équations.
Quelles 3 questions un jury pourrait poser dessus, et que répondre ?
```

**Relecture indépendante** (dans une session neuve, après `/clear`) :

```text
Tu n'as pas écrit ce code. Relis [fichier] en cherchant activement les erreurs :
conventions de pose, unités, mise à l'échelle de K, différences entre méthodes.
Ne corrige rien : liste les problèmes par ordre de gravité.
```
