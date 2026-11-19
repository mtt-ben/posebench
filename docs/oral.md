# Présentation orale — mercredi 25 novembre 2026

> 10 min de présentation + 5 min de questions. Slides en PDF sur Moodle **avant 9 h le 25 nov**.
> Version 2 (19 nov) : **partie 1 = le travail et les hypothèses de départ** (sans aucun résultat),
> **partie 2 = analyse des résultats, hypothèse par hypothèse**. Tous les chiffres viennent de
> `results/tables/` (run complet du 11 nov, 450 paires par dataset, config figée) et du contrôle
> `c3vd_drift_check.csv` du 19 nov ; à revérifier si quelque chose est relancé.
> Fichiers pour les slides : `results/slides_kit.zip` (`python scripts/07_slides_kit.py`).

## Fil rouge

1. **Partie 1 : ce que j'ai fait et ce que j'attendais.** On pose la question, on formule 4 hypothèses
   comme des **prédictions vérifiables** (« si H est vraie, on doit voir… »), puis on décrit le dispositif
   qui permet de les tester. Pas de résultats.
2. **Transition** (une phrase) : « Voici ce que j'attendais ; voyons ce que les mesures disent. »
3. **Partie 2 : une slide par hypothèse**, avec un verdict clair (confirmée / nuancée / non confirmée /
   non testée), puis un bilan.

Message final en une phrase :

> Les matchers profonds **gardent leur avantage** en endoscopie, SIFT perd deux fois plus ; mais ce qui
> compte, c'est **l'apprentissage**, pas l'absence de détecteur, et la précision de la vérité terrain
> limite ce qu'on peut conclure entre méthodes profondes.

## Les 4 hypothèses de départ (à présenter telles quelles en partie 1)

Elles viennent de la proposition de projet (`docs/plan_projet.md`, section 2), reformulées en prédictions.

| | Hypothèse | Pourquoi on y croyait | Prédiction mesurable |
|---|---|---|---|
| **H1** | Sur photos naturelles, les méthodes profondes battent SIFT. | C'est ce que montrent les articles (SuperGlue, LoFTR, RoMa) sur des datasets proches. | AUC@10 ETH3D : méthodes profondes > SIFT, avec un écart plus grand sur les paires difficiles. |
| **H2** | En endoscopie, **toutes** les méthodes se dégradent. | Les réseaux n'ont jamais vu de côlon ; les images ont peu de texture, des reflets, un fort fisheye. | Écart de domaine (AUC@10 C3VD − AUC@10 ETH3D) négatif pour les 4 méthodes. |
| **H3** | Les méthodes **sans détecteur** (LoFTR, RoMa) se dégradent moins que SIFT. *Question associée : et moins que SuperPoint+LightGlue, qui garde un détecteur ?* | Dans une zone lisse, un détecteur trouve peu de points, alors qu'une méthode sans détecteur peut apparier partout. | Écart de domaine : LoFTR, RoMa < SIFT (en valeur absolue), et si l'idée du détecteur est juste, LoFTR, RoMa < SP+LightGlue. |
| **H4** | Reflets spéculaires et grands mouvements restent difficiles **pour tous**. | Un reflet bouge avec la caméra (faux point) ; un grand mouvement change beaucoup l'apparence. | L'AUC baisse quand le niveau de difficulté monte, pour toutes les méthodes ; échecs concentrés sur les reflets. |

## Plan des slides (10 slides, ~9 min 40)

### Partie 1 — Le travail et les hypothèses (~4 min 30)

| # | Titre | Message | Visuel | Durée |
|---|---|---|---|---|
| 1 | Matchers profonds et endoscopie : l'avantage survit-il au changement de domaine ? | Sujet et question en une phrase. | `exemple_eth3d_*.jpg` et `exemple_c3vd_*_brute.jpg` côte à côte | 0:20 |
| 2 | Pourquoi estimer le mouvement de l'endoscope ? | Retrouver le mouvement de la caméra entre deux images est la base de la reconstruction 3D et de la navigation dans le côlon. Les méthodes récentes sont entraînées sur des photos de rues et de bâtiments. Fonctionnent-elles dans un côlon (peu de texture, reflets, fisheye) ? | Image C3VD brute | 0:50 |
| 3 | Quatre hypothèses de départ | Le tableau H1-H4 ci-dessus, en version courte : une ligne par hypothèse + « ce qu'on doit voir si elle est vraie ». Dire explicitement : « je vérifierai chacune dans la deuxième partie ». | Texte (tableau à 2 colonnes : hypothèse / prédiction) | 1:10 |
| 4 | Méthode : quatre matchers, un seul pipeline | 4 méthodes de trois familles : détecteur fait à la main (SIFT, 2004), détecteur appris (SuperPoint+LightGlue), sans détecteur (LoFTR semi-dense, RoMa dense). Poids publiés, aucun réentraînement. Tout le reste est identique : image 1024 px, 2048 matches au plus, même RANSAC, même vérité terrain. Mesure : erreur de rotation et de **direction** de translation, résumée par l'**AUC@10°** ; **écart de domaine** = AUC C3VD − AUC ETH3D. | `pipeline.png` ; en option, 1 vignette `matches_roma_c3vd.png` pour montrer ce qu'est un « match » | 1:10 |
| 5 | Données : deux mondes, 450 paires chacun | ETH3D : 12 scènes, appareil photo, poses très précises. C3VD : coloscopie sur fantôme en silicone, 4 vidéos, poses mesurées. Ce que j'ai implémenté : correction du fisheye (modèle de Scaramuzza), validation de la convention de pose par la profondeur, paires choisies d'après le **mouvement réel**, 3 niveaux de difficulté (ETH3D : angle de vue ; C3VD : distance parcourue). | `pairs_histograms.png` + `c3vd_undistort_0035.png` | 1:00 |

**Transition (à dire) :** « Voilà ce que j'attendais et comment je l'ai mesuré. Voyons maintenant, hypothèse
par hypothèse, ce que disent les 3600 estimations de pose. »

### Partie 2 — Analyse des résultats (~5 min 10)

| # | Titre | Message et verdict | Visuel | Durée |
|---|---|---|---|---|
| 6 | H1 — Sur photos naturelles, les méthodes profondes dominent ✔ | **Confirmée.** AUC@10 ETH3D : RoMa 98,4, LoFTR 96,1, SP+LG 94,9, SIFT 84,3. Sur les paires difficiles, SIFT perd 6 points (87,0 → 80,7), les profondes 1 à 3. Expliquer une fois la lecture de la courbe : « à x degrés d'erreur tolérée, quelle part des paires est bonne ? ». Nuance : ETH3D est presque saturé pour les profondes, il les départage peu. | `auc_curves.png` (montrer d'abord le panneau ETH3D) | 1:00 |
| 7 | H2 — En endoscopie, tout le monde se dégrade ✔ | **Confirmée.** AUC@10 C3VD : RoMa 74,0, LoFTR 71,6, SP+LG 67,2, SIFT 34,5. Écart de domaine de −24 à −50 points. Nuance : une partie de la perte des profondes vient de la mesure (courbe grise = bruit de la vérité terrain, RoMa est collé dessus). | `auc_curves.png` (panneau C3VD) + `domain_gap.png` | 0:50 |
| 8 | H3 — Sans détecteur : mieux que SIFT, pas mieux que SuperPoint+LightGlue ~ | **Confirmée contre SIFT, non démontrée contre SP+LG.** Écart de domaine : RoMa −24,4, LoFTR −24,5, SP+LG −27,7, SIFT −49,8. Entre méthodes profondes : seulement 3 points, et sans la vidéo suspecte `trans_t2_c` presque plus rien (−18,8 / −18,5 / −19,2). SIFT reste loin dans tous les cas (−39 au mieux). Conclusion : c'est **l'apprentissage** qui fait la différence, pas l'absence de détecteur. | `domain_gap.png` puis `c3vd_robustness.png` | 1:10 |
| 9 | H4 — Grands mouvements et reflets : pas ce qu'on attendait ✘ / ? | **Grands mouvements : non confirmée.** ETH3D : baisse faible (profondes −1 à −3 points, SIFT −6). C3VD : c'est l'inverse, les paires « faciles » (1-3 mm) sont les moins bien réussies (RoMa 61,8 / 77,9 / 82,7), parce que le bruit de la vérité terrain (≈ 0,36 mm) pèse lourd sur un petit déplacement. Nos « grands » mouvements restent modérés (≤ 30°, ≤ 12 mm). **Reflets : non testé** (pas d'analyse des zones spéculaires). Ce que montrent les échecs : SIFT manque de matches (≈ 30 sur ses paires ratées) ; les profondes « ratent » surtout là où la vérité terrain dérive. | `auc_by_level.png` + 2-3 vignettes de `c3vd_failures.png` (une par colonne) | 1:20 |
| 10 | Bilan des hypothèses et limites | Tableau récapitulatif (ci-dessous). Limites : fantôme et non vrai tissu, 4 vidéos d'un seul côlon, vérité terrain C3VD imparfaite, ETH3D saturé, niveaux non comparables entre datasets, pas de test statistique entre méthodes profondes. Suite : C3VDv2 (plus de vidéos, débris), EndoSLAM (tissu réel), analyse des reflets. | Tableau | 0:50 |

Si le temps manque : raccourcir la slide 5 (garder seulement l'histogramme) et fusionner les slides 6 et 7
(une seule figure, `auc_curves.png`).

### Tableau de bilan (slide 10)

| Hypothèse | Verdict | Preuve principale |
|---|---|---|
| H1 Profondes > SIFT sur photos | ✔ confirmée | AUC@10 95-98 contre 84 |
| H2 Tout le monde se dégrade | ✔ confirmée | écart de domaine de −24 à −50 |
| H3 Sans détecteur se dégrade moins | ✔ contre SIFT · ~ contre SP+LG | −24 contre −50 ; −24 contre −28 (−19 contre −19 sans la vidéo suspecte) |
| H4 Grands mouvements, reflets difficiles | ✘ mouvements · ? reflets | pas de baisse nette avec la difficulté ; reflets non mesurés |

### Conseils pour les figures

- Une figure par slide, en grand ; dire à voix haute quoi regarder (« la courbe jaune, c'est SIFT »).
- Mêmes couleurs partout : **RoMa bleu, LoFTR orange, SP+LightGlue vert, SIFT jaune**.
- Partie 1 : **aucun chiffre de résultat**. Les dessins de matches peuvent illustrer « ce qu'est un match »,
  mais sans commenter qui gagne.
- Chaque slide de la partie 2 commence par l'hypothèse (rappel en une ligne) et finit par le verdict.
- Slides de secours : `c3vd_error_vs_baseline.png` (pour la question sur les paires faciles),
  `matches_*_eth3d.png`, `tables/final_table.tex`.

### Chiffres de secours

| | RoMa | LoFTR | SP+LightGlue | SIFT |
|---|---|---|---|---|
| AUC@10 ETH3D (facile / moyen / difficile) | 98,8 / 98,8 / 97,8 | 97,1 / 95,9 / 95,7 | 96,9 / 94,5 / 93,5 | 87,0 / 85,8 / 80,7 |
| AUC@10 ETH3D (toutes) | 98,4 | 96,1 | 94,9 | 84,3 |
| AUC@10 C3VD (facile / moyen / difficile) | 61,8 / 77,9 / 82,7 | 59,2 / 76,0 / 80,2 | 48,9 / 73,8 / 79,3 | 33,1 / 33,3 / 37,8 |
| AUC@10 C3VD (toutes) | 74,0 | 71,6 | 67,2 | 34,5 |
| Écart de domaine (toutes) | −24,4 | −24,5 | −27,7 | −49,8 |
| Écart de domaine sans `trans_t2_c` | −18,8 | −18,5 | −19,2 | −39,1 |
| Paires C3VD à plus de 10° | 15 | 15 | 33 | 209 |
| Matches médians C3VD (inliers) | 2048 (1832) | 2048 (1392) | 259 (122) | 40 (15) |
| Temps par paire (RTX 4060 Laptop) | 1,1 s | 0,4-0,6 s | 0,08-0,11 s | 0,12-0,17 s (CPU) |

Précision de la vérité terrain C3VD (comparée à une pose calculée avec la profondeur) : 0,23° en rotation,
2,3° en direction de translation, 0,36 mm en position (médianes). Dans `trans_t2_c`, l'écart grandit avec le
temps entre les deux images (~0,15 mm sous 30 images, ~0,63 mm au-delà de 100) : dérive probable, non prouvée.

## 10 questions probables du jury

**1. C3VD est un fantôme en silicone : vos conclusions valent-elles pour un vrai patient ?**
Pas entièrement, et c'est la première limite. Le fantôme a été choisi parce qu'il donne une vérité terrain
précise : sans elle, on ne peut rien mesurer. Le vrai tissu ajoute du mucus, des déformations et plus de
reflets, donc tout serait sans doute plus difficile. La suite logique est EndoSLAM (organes de porc) ou les
vidéos « avec débris » de C3VDv2.

**2. La vérité terrain de C3VD est-elle assez précise pour départager les méthodes ?**
Pour départager SIFT des méthodes profondes, oui. Pour départager RoMa de LoFTR, non. On l'a mesurée :
environ 2° d'erreur sur la direction du déplacement, et RoMa est déjà à ce niveau. Dans une vidéo, elle
semble aussi dériver avec le temps. On a refait le calcul sans ces paires : le classement ne change pas et
SIFT perd toujours deux fois plus. C'est pour ça qu'on met l'AUC@10° en avant plutôt que l'AUC@5°.

**3. RoMa est premier partout : pourquoi dire que H3 n'est pas démontrée ?**
Parce que l'écart avec SuperPoint+LightGlue est petit (3 points d'écart de domaine) et qu'il disparaît
presque sans la vidéo suspecte (−18,8 contre −19,2). Avec 4 vidéos d'un seul côlon, je ne peux pas
affirmer une différence aussi fine. Je n'ai pas fait de test statistique ; un intervalle de confiance par
rééchantillonnage des paires (bootstrap) serait l'outil. La différence avec SIFT, elle, est de 20 à
30 points et se voit dans tous les sous-ensembles.

**4. Pourquoi l'AUC et pas simplement l'erreur moyenne ?**
Une seule paire complètement ratée (180°) suffit à faire exploser une moyenne. L'AUC répond à une question
concrète : « quelle part des paires est bien estimée, et à quel point ? ». C'est aussi la mesure standard
des articles (SuperGlue, LoFTR, LightGlue, RoMa), donc nos chiffres leur sont comparables.

**5. Pourquoi les paires « faciles » de C3VD sont-elles moins bien réussies que les « difficiles » ?**
Le niveau dépend de la distance parcourue (1-3 mm pour « facile »). Sur un déplacement de 1 mm, une erreur
de 0,36 mm de la vérité terrain fausse la direction de près de 20°, alors que sur 10 mm elle ne compte
presque plus. La difficulté des paires « faciles » vient donc surtout de la mesure, pas des méthodes
(figure `c3vd_error_vs_baseline.png`). C'est aussi pour ça que H4 n'a pas pu être confirmée sur C3VD.

**6. Les méthodes profondes n'ont-elles pas déjà vu ETH3D pendant leur entraînement ?**
LoFTR, LightGlue et RoMa sont entraînés principalement sur MegaDepth et ScanNet, pas sur ETH3D : c'est
justement pour ça qu'on n'a pas pris MegaDepth-1500. *À vérifier avant l'oral* dans les articles (et
DINOv2, utilisé par RoMa, est pré-entraîné sur une énorme base de photos dont on ne connaît pas le
détail). Même en cas de biais, il porterait sur ETH3D, et il réduirait l'écart de domaine mesuré, pas l'inverse.

**7. Les méthodes ont-elles vraiment été traitées de la même façon ?**
Oui pour tout ce qu'on contrôle : mêmes images, même taille, même plafond de 2048 matches, même RANSAC, même
vérité terrain, réglages figés avant les runs complets. Les seules différences viennent des
implémentations officielles : RoMa travaille en couleur, les autres en niveaux de gris ; RoMa
redimensionne l'image en interne. On les a gardées pour ne pas « abîmer » une méthode. SIFT ne
remplit pas le plafond de matches : c'est sa limite, pas un réglage.

**8. Vous parliez des reflets dans l'hypothèse : pourquoi ne pas les avoir testés ?**
Il aurait fallu repérer les zones de reflet dans chaque image (pixels saturés), puis regarder si les
erreurs augmentent avec la part de reflets. Je ne l'ai pas fait faute de temps, et je préfère dire
« non testé » plutôt que conclure sans mesure. Dans la galerie d'échecs, la cause principale visible est
autre : le manque de matches pour SIFT, la vérité terrain pour les autres.

**9. Une de ces méthodes est-elle utilisable en temps réel pendant une coloscopie ?**
Sur une carte graphique de portable : SuperPoint+LightGlue fait une paire en 0,08 à 0,11 s (environ 10 par
seconde), avec une précision presque égale à celle de RoMa une fois les paires suspectes retirées
(75,7 contre 79,6). RoMa est le plus précis mais prend environ 1 s par paire. Le temps réel n'était pas
l'objectif ici.

**10. Comment avez-vous utilisé l'IA dans ce projet ?**
Le code a été écrit avec Claude Code (un assistant de programmation), à partir d'un plan que j'ai fixé.
J'ai pris les décisions scientifiques : datasets, critères de paires, métriques, réglages. J'ai vérifié
chaque étape par des tests automatiques (58 tests) et des contrôles indépendants : scène synthétique,
convention de pose validée par la profondeur, reproductibilité. *Vérifier la politique du cours et
adapter la phrase.*

### Questions bonus

- **Pourquoi seulement la direction de la translation ?** Avec deux images, on ne peut pas distinguer
  1 mm devant un petit objet de 1 cm devant un objet dix fois plus gros : seule la direction est mesurable.
- **Pourquoi ne pas réentraîner les réseaux sur l'endoscopie ?** La question est justement ce qu'ils
  valent tels quels ; réentraîner est la suite naturelle mais demande des données avec vérité terrain.
- **Pourquoi pas ORB ?** Il est plus faible que SIFT ; SIFT suffit comme référence classique.
- **Pourquoi les niveaux ne sont-ils pas les mêmes sur les deux datasets ?** On ne peut pas avoir les
  mêmes mouvements dans une rue et dans un côlon (ETH3D tourne de 8 à 25°, C3VD avance avec 2 à 6° de
  rotation) : l'écart de domaine est donc calculé sur toutes les paires.

## À faire avant le 25

- [ ] Vérifier les données d'entraînement de LoFTR, LightGlue et RoMa (question 6).
- [ ] Vérifier la politique du cours sur l'IA (question 10).
- [x] Schéma du pipeline avec les bons réglages : `pipeline.png` dans `results/slides_kit.zip`.
- [ ] Faire les slides à partir de `results/slides_kit.zip` (voir `LISEZMOI.txt` dedans).
- [ ] Choisir 2-3 vignettes de `c3vd_failures.png` pour la slide 9.
- [ ] Répéter à voix haute et chronométrer (objectif : 9 min 30).
- [ ] Déposer le PDF sur Moodle avant 9 h le 25 nov.
