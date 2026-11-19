# Présentation orale — mercredi 25 novembre 2026

> 10 min de présentation + 5 min de questions. Slides en PDF sur Moodle **avant 9 h le 25 nov**.
> Préparé le 19 nov (étape 7). Tous les chiffres viennent de `results/tables/` (run complet du 11 nov,
> 450 paires par dataset, config figée) ; à revérifier si quelque chose est relancé.

## Message à faire passer en une phrase

> Les matchers profonds, entraînés sur des photos naturelles, **gardent leur avantage** en endoscopie :
> tout le monde se dégrade, mais SIFT perd **deux fois plus** (−50 points d'AUC@10 contre −24 à −28).

Trois chiffres à retenir : **AUC@10**, **taux d'échec** (0 % pour tous : on compte donc les paires
« ratées » à plus de 10°), **écart de domaine**.

## Plan des slides (10 slides, ~10 min)

| # | Titre | Message (ce que le jury doit retenir) | Visuel | Durée |
|---|---|---|---|---|
| 1 | Matchers profonds et endoscopie : l'avantage survit-il au changement de domaine ? | Le sujet et la question en une phrase. | Une image ETH3D et une image C3VD côte à côte | 0:30 |
| 2 | Pourquoi estimer le mouvement de l'endoscope ? | Retrouver le mouvement de la caméra entre deux images est la base de la reconstruction 3D et de la navigation dans le côlon. Mais les images endoscopiques sont difficiles : peu de texture, reflets, champ très large (fisheye), tissus mous. | Image C3VD brute (fisheye) | 1:00 |
| 3 | Question et hypothèse | Les méthodes apprises sur des photos de rue gardent-elles leur avance sur SIFT (méthode classique, 2004) en endoscopie ? Hypothèse : tout le monde se dégrade, les méthodes profondes moins que SIFT, et les méthodes sans détecteur (LoFTR, RoMa) le moins. | Texte | 0:45 |
| 4 | Quatre méthodes, de la plus classique à la plus récente | SIFT (points + descripteurs faits à la main) → SuperPoint+LightGlue (points appris + appariement appris) → LoFTR (sans détecteur, semi-dense) → RoMa (dense). Poids publiés, aucun réentraînement. | Une paire C3VD avec les matches de chaque méthode (`results/figures/checks/matches_*_c3vd.png`) | 1:00 |
| 5 | Un seul pipeline, seul le matcher change | Images à la même taille (1024 px), même plafond de 2048 matches, même RANSAC (MAGSAC, 1 px) puis `recoverPose` d'OpenCV, comparaison à la vérité terrain. Erreur en degrés : rotation et **direction** de translation (l'échelle est inconnue avec 2 images). Score = **AUC** de la plus grande des deux erreurs, à 5°/10°/20°. | Schéma du pipeline (celui de la proposition) | 1:15 |
| 6 | Deux datasets, 450 paires chacun | ETH3D : 12 scènes extérieures et intérieures, appareil photo, poses très précises. C3VD : coloscopie sur fantôme en silicone, 4 vidéos, poses mesurées. Travail fait : correction du fisheye (modèle de Scaramuzza), validation de la convention de pose, paires choisies d'après le **mouvement réel**, 3 niveaux de difficulté. | `pairs_histograms.png` + avant/après correction (`checks/c3vd_undistort_0035.png`) | 1:15 |
| 7 | Résultat 1 : tout le monde se dégrade en endoscopie | ETH3D : RoMa 98, LoFTR 96, SP+LG 95, SIFT 84 (AUC@10). C3VD : RoMa 74, LoFTR 72, SP+LG 67, **SIFT 35**. Même ordre sur les deux datasets. | `auc_curves.png` | 1:15 |
| 8 | Résultat 2 : SIFT perd deux fois plus | Écart de domaine : RoMa −24, LoFTR −25, SP+LG −28, SIFT −50. La différence entre méthodes sans détecteur et SP+LightGlue est petite (3 points). | `domain_gap.png` | 1:00 |
| 9 | Pourquoi ça rate ? | SIFT : trop peu de matches (sur ses paires ratées, ≈ 30 par paire dont ≈ 11 inliers) → 209 paires sur 450 à plus de 10°. Méthodes profondes : 15 à 33 paires ratées seulement, et souvent à cause de la vérité terrain elle-même (bruit ≈ 0,36 mm, qui pèse lourd sur un déplacement de 1 mm). Sans les paires suspectes, le classement ne change pas. | `c3vd_failures.png` (2-3 vignettes de chaque colonne) ; en secours `c3vd_error_vs_baseline.png` | 1:15 |
| 10 | Conclusion et limites | Oui, l'avantage des méthodes profondes survit, et il grandit même. Limites : fantôme et non vrai tissu, 4 vidéos d'un seul côlon, ETH3D presque saturé, niveaux non comparables entre datasets, vérité terrain C3VD imparfaite. Suite : C3VDv2 (plus de vidéos, débris), EndoSLAM (tissu réel). | Texte + tableau de l'écart de domaine (`tables/domain_gap.tex`) | 0:45 |

Total : ~10 min. Si le temps manque, fusionner les slides 2 et 3, et raccourcir la 6.

### Conseils pour les figures

- **Une figure par slide**, en grand. Dire à voix haute ce qu'il faut regarder (« la courbe jaune, c'est SIFT »).
- Mêmes couleurs partout : **RoMa bleu, LoFTR orange, SP+LightGlue vert, SIFT jaune**.
- `auc_curves.png` : expliquer une seule fois comment lire la courbe (« à 10° d'erreur tolérée, quelle part des
  paires est bonne ? »). La courbe grise sur C3VD = le bruit de la vérité terrain : RoMa ne peut pas faire mieux.
- `auc_by_level.png` est à garder en **slide de secours** (question sur les niveaux de difficulté) : les paires
  « faciles » de C3VD sont les moins bien réussies, ce qui demande une explication (voir question 5).
- Figures de contrôle non versionnées (régénérer si besoin, voir `results/README.md`) :
  `python scripts/checks/matchers_check.py` (dessins de matches) et `python scripts/checks/c3vd_check.py`
  (avant/après correction).

### Chiffres de secours (à avoir sous la main)

| | RoMa | LoFTR | SP+LightGlue | SIFT |
|---|---|---|---|---|
| AUC@10 ETH3D | 98,4 | 96,1 | 94,9 | 84,3 |
| AUC@10 C3VD | 74,0 | 71,6 | 67,2 | 34,5 |
| Écart de domaine | −24,4 | −24,5 | −27,7 | −49,8 |
| AUC@10 C3VD sans `trans_t2_c` | 79,6 | 77,6 | 75,7 | 45,2 |
| Paires C3VD à plus de 10° | 15 | 15 | 33 | 209 |
| Matches médians C3VD (inliers) | 2048 (1832) | 2048 (1392) | 259 (122) | 40 (15) |
| Temps par paire (RTX 4060 Laptop) | 1,1 s | 0,4-0,6 s | 0,08-0,11 s | 0,12-0,17 s (CPU) |

Précision de la vérité terrain C3VD (comparaison avec une pose calculée à partir de la profondeur) :
0,23° en rotation, 2,3° en direction de translation, 0,36 mm en position (médianes).

## 10 questions probables du jury

**1. C3VD est un fantôme en silicone : vos conclusions valent-elles pour un vrai patient ?**
Pas entièrement, et c'est la première limite. Le fantôme a été choisi parce qu'il donne une vérité terrain
précise : sans elle, on ne peut rien mesurer. Le vrai tissu ajoute du mucus, des déformations et plus de
reflets, donc tout serait sans doute plus difficile. La suite logique est EndoSLAM (organes de porc) ou les
vidéos « avec débris » de C3VDv2.

**2. La vérité terrain de C3VD est-elle assez précise pour départager les méthodes ?**
Pour départager SIFT des méthodes profondes, oui. Pour départager RoMa de LoFTR, pas vraiment. On l'a
mesurée : environ 2° d'erreur sur la direction du déplacement, et RoMa est déjà à ce niveau (courbe grise).
Dans une vidéo, elle semble aussi dériver avec le temps. On a donc refait le calcul sans ces paires : le
classement ne change pas et SIFT perd toujours deux fois plus (−39 contre −19). C'est pour ça qu'on met
l'AUC@10° en avant plutôt que l'AUC@5°.

**3. Pourquoi l'AUC et pas simplement l'erreur moyenne ?**
Une seule paire complètement ratée (180°) suffit à faire exploser une moyenne. L'AUC répond à une question
concrète : « quelle part des paires est bien estimée, et à quel point ? ». C'est aussi la mesure standard
des articles (SuperGlue, LoFTR, LightGlue, RoMa), donc nos chiffres leur sont comparables.

**4. Pourquoi ne mesurer que la direction de la translation ?**
Avec deux images seules, on ne peut pas savoir si la caméra a bougé de 1 mm devant un petit objet ou de
1 cm devant un objet dix fois plus gros : l'image est la même. Seule la direction est mesurable, comme dans
tous les benchmarks de pose relative.

**5. Pourquoi les paires « faciles » de C3VD sont-elles moins bien réussies que les « difficiles » ?**
Le niveau dépend de la distance parcourue (1-3 mm pour « facile »). Sur un déplacement de 1 mm, une erreur
de 0,36 mm de la vérité terrain fausse la direction de près de 20°, alors que sur 10 mm elle ne compte
presque plus. La difficulté « facile » vient donc surtout de la mesure, pas des méthodes
(figure `c3vd_error_vs_baseline.png`).

**6. Les méthodes profondes n'ont-elles pas déjà vu ETH3D pendant leur entraînement ? Le duel serait biaisé.**
LoFTR, LightGlue et RoMa sont entraînés principalement sur MegaDepth et ScanNet, pas sur ETH3D : c'est
justement pour ça qu'on n'a pas pris MegaDepth-1500. *À vérifier avant l'oral* dans les articles (et
DINOv2, utilisé par RoMa, est pré-entraîné sur une énorme base de photos dont on ne connaît pas le
détail). Même en cas de biais, il porterait sur ETH3D, et il réduirait l'écart de domaine mesuré, pas l'inverse.

**7. Pourquoi ne pas avoir réentraîné les réseaux sur des images endoscopiques ?**
Parce que la question est justement : que valent-ils **tels quels**, hors de leur domaine ? Réentraîner
est la suite naturelle (il existe des travaux sur des matchers spécialisés en endoscopie), mais il faudrait
des données d'entraînement avec vérité terrain et beaucoup plus de temps de calcul.

**8. Les méthodes ont-elles vraiment été traitées de la même façon ?**
Oui pour tout ce qu'on contrôle : mêmes images, même taille, même plafond de 2048 matches, même RANSAC, même
vérité terrain, réglages figés avant les runs complets. Les seules différences viennent des
implémentations officielles : RoMa travaille en couleur, les autres en niveaux de gris ; RoMa
redimensionne l'image en interne. On les a gardées pour ne pas « abîmer » une méthode. SIFT ne
remplit pas le plafond de matches : c'est sa limite, pas un réglage.

**9. Une de ces méthodes est-elle utilisable en temps réel pendant une coloscopie ?**
Sur une carte graphique de portable : SuperPoint+LightGlue fait une paire en 0,08 à 0,11 s (environ 10 par seconde), et
c'est un bon compromis (67 d'AUC@10, 76 sans la vidéo suspecte, contre 74 et 80 pour RoMa). RoMa est le
plus précis mais prend environ 1 s par paire. Le temps réel n'était pas l'objectif ici.

**10. Comment avez-vous utilisé l'IA dans ce projet ?**
Le code a été écrit avec Claude Code (un assistant de programmation), à partir d'un plan que j'ai fixé.
J'ai pris les décisions scientifiques : datasets, critères de paires, métriques, réglages. J'ai vérifié
chaque étape par des tests automatiques (58 tests) et des contrôles indépendants : scène synthétique,
convention de pose validée par la profondeur, reproductibilité. *Vérifier la politique du cours et
adapter la phrase.*

### Questions bonus (si le temps le permet)

- **Pourquoi pas ORB ?** Il est plus faible que SIFT ; SIFT suffit comme référence classique.
- **Que se passe-t-il avec les reflets ?** Ce n'est pas analysé séparément : ce n'est pas apparu comme la
  cause principale des échecs, qui viennent du manque de matches pour SIFT et des petits déplacements
  pour les autres.
- **Pourquoi les niveaux ne sont-ils pas les mêmes sur les deux datasets ?** On ne peut pas avoir les mêmes
  mouvements dans une rue et dans un côlon : ETH3D tourne beaucoup (8 à 25°), C3VD avance surtout (2 à 6°
  de rotation). C'est pour ça que l'écart de domaine est calculé sur toutes les paires.

## À faire avant le 25

- [ ] Vérifier les données d'entraînement de LoFTR, LightGlue et RoMa (question 6).
- [ ] Vérifier la politique du cours sur l'IA (question 10).
- [ ] Choisir les vignettes de `c3vd_failures.png` pour la slide 9 (2-3 par colonne).
- [x] Schéma du pipeline avec les bons réglages : `pipeline.png` dans `results/slides_kit.zip` (script `07_slides_kit.py`).
- [ ] Faire les slides à partir de `results/slides_kit.zip` (voir `LISEZMOI.txt` dedans).
- [ ] Répéter à voix haute et chronométrer (objectif : 9 min 30).
- [ ] Déposer le PDF sur Moodle avant 9 h le 25 nov.
