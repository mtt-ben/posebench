# Plan du projet : matching de caractéristiques et pose relative (naturel vs endoscopique)

> Document de référence du projet. À mettre à jour quand une décision change.
> Dernière mise à jour : 11 novembre 2026. Le plan détaillé du code est dans `docs/plan_code.md`.

## 0. Comment travailler avec l'utilisateur
- Répondre en **français** (termes techniques anglais acceptés : matcher, matches, RANSAC...).
- L'utilisateur est en cours **biomédical, pas ingénieur IA** : expliquer simplement, sans équations inutiles, avec des exemples concrets. Il veut comprendre, pas seulement obtenir du code.
- Ne pas affirmer qu'un lien, un format ou une licence est correct sans l'avoir vérifié ; dire ce qui est vérifié et ce qui ne l'est pas.

## 1. Cadre du cours
- Projet **individuel** en reconstruction 3D : ré-implémentation, comparaison de plusieurs algorithmes sur un même dataset, ou nouvelle approche. Ici : **comparaison d'algorithmes**.
- Proposition de 1 à 2 pages (PDF) sur Moodle, due le **10 octobre** (statut à confirmer avec l'utilisateur : la date est dépassée). Structure : sujet et contexte, méthodologie avec schéma du pipeline, ce qui est (ré)implémenté, données, métriques. Le choix du projet doit être discuté avec un instructeur.
- Présentation orale de 10 min + 5 min de questions, dans les 3 à 4 dernières semaines du cours. **Date : mercredi 25 novembre 2026** (confirmée par l'utilisateur le 19 nov). Slides en PDF sur Moodle **avant 9 h le 25 novembre**.
- Rapport final PDF, **15 pages maximum** (références comprises), au plus tard le **8 décembre**.

## 2. Question de recherche
Les matchers par apprentissage profond, entraînés sur des photos naturelles, gardent-ils leur avantage sur SIFT quand on passe à des images endoscopiques ? On mesure la précision de la **pose relative de caméra** (R et direction de t) sur un jeu de données naturel et un jeu médical.

**Finalité (précisée par l'utilisateur le 2 déc 2026) :** l'intérêt des matchers denses (LoFTR, RoMa) est, à terme, de **reconstruire la surface du côlon** (correspondances partout, donc surface continue) puis de **simuler des déformations** pour un vrai côlon, bien plus déformable que le fantôme rigide de C3VD. Ce projet est la première marche : vérifier sur un cas rigide avec vérité terrain que ces correspondances restent fiables en endoscopie. Écrit dans le brouillon du rapport (sections 1, 5.3, 5.4, 6).

**Hypothèse :** les matchers profonds battent SIFT sur images naturelles ; sur endoscopie tout le monde se dégrade, mais les méthodes sans détecteur (LoFTR, RoMa) se dégradent moins que SIFT. Reflets spéculaires et grands mouvements restent difficiles pour tous.

## 3. Méthodes comparées (toutes open source)
| Méthode | Source |
|---|---|
| SIFT (baseline classique) | OpenCV |
| SuperPoint + LightGlue | paquet `lightglue` (LightGlue : Apache-2.0 ; poids SuperPoint à licence plus restrictive, sans importance pour un projet de cours) |
| LoFTR | Kornia |
| RoMa (dense) | paquet `romatch` |

Option : ORB comme baseline faible. Aucun entraînement : on réutilise les poids pré-entraînés (téléchargés automatiquement, sans compte : **vérifié le 11 nov** pour SuperPoint, LightGlue, LoFTR outdoor, RoMa outdoor et DINOv2, 1,7 Go en tout).

## 4. Pipeline (identique pour toutes les méthodes, seule l'étape 2 change)
1. Paire d'images + matrice caméra K.
2. Matcher → liste de matches (avec des erreurs). Même nombre maximal de matches pour tous (RoMa : sous-échantillon aléatoire).
3. Matrice essentielle + RANSAC (OpenCV, mêmes réglages pour tous, par ex. `USAC_MAGSAC` avec un seuil fixe en pixels) puis `recoverPose` → R et t estimés.
4. Comparaison avec R et t de vérité terrain.
5. Erreurs en degrés : rotation, et direction de translation (l'échelle est inconnue avec deux images, donc on ne compare que la direction).

Réglages fixés pour tous : taille d'image, nombre maximal de matches, RANSAC.

## 5. Métriques
- Erreur de rotation (degrés) ; erreur de direction de translation (degrés).
- **AUC de pose @ 5°, 10°, 20°** : on prend la plus grande des deux erreurs par paire, puis l'aire sous la courbe « fraction de paires sous un seuil ». Score principal.
- Erreur médiane ; **taux d'échec** (paires sans pose estimable).
- Nombre de matches ; temps par paire ; mémoire GPU (secondaires).
- **Écart de domaine** : même score (par ex. AUC@10) sur le jeu médical moins sur ETH3D, par méthode.
- Résultats par dataset, par méthode et par niveau de difficulté. Si le temps le permet : analyse des zones spéculaires / peu texturées.

## 6. Données
Aucune inscription nécessaire d'après les pages officielles (non testé par nous). Pas de « paires toutes faites » : on **fabrique les paires** à partir de séquences avec poses. Fait le 11 nov : **450 paires par dataset**, 150 par niveau (facile, moyen, difficile) ; critères dans `configs/default.yaml` (section `pairs`) et `NOTES.md`.

### Naturel : ETH3D (13 scènes d'entraînement, DSLR, poses de haute précision)
- Lien : `https://www.eth3d.net/data/multi_view_training_dslr_undistorted.7z` (archive `.7z` lourde ; images non distordues + calibration au format texte COLMAP). Licence CC BY-NC-SA 4.0.
- **Résolu (nov.) :** archive téléchargée, 13 scènes dans `data/raw/eth3d/`. Ancien problème : l'utilisateur avait eu `ERR_EMPTY_RESPONSE` depuis `www.eth3d.net` alors que le site répond de notre côté. Pistes : autre réseau ou sans VPN, `eth3d.net` sans `www`, téléchargement scène par scène (à confirmer sur la page « Datasets »), `curl -L -C - -O` / `wget -c` pour reprendre. Les copies Hugging Face trouvées ne sont pas officielles et ne conviennent pas (profondeur seule, ou 49 Go).
- Pose relative (COLMAP `images.txt`, monde vers caméra) : `R_rel = R2 @ R1.T`, `t_rel = t2 - R_rel @ t1`.
- Les images sont très grandes : les réduire (~1000 px de large) **et réduire K dans les mêmes proportions**.
- Choix des paires (fait le 11 nov) : couples de la même scène ; niveau = angle entre les directions de vue (5-10°, 10-20°, 20-30°) ; au moins 100 points 3D communs **et** 5 % de recouvrement ; rotation ≤ 40° (exclut les photos prises penchées, ~90° autour de l'axe, qui avantageraient SIFT) ; paires réparties le plus également possible entre scènes (sinon `facade` = 55 %). La scène `terrains` ne donne aucune paire (angles < 5° ou > 60°) : 12 scènes utilisées.
- Plan B si ETH3D est inaccessible : MegaDepth-1500 (paires, K et poses déjà fournies, mais LoFTR, LightGlue et RoMa y ont été entraînés, donc biais en leur faveur à signaler).

### Médical principal : C3VD (coloscopie, fantôme en silicone)
- Page : `https://durr.jhu.edu/C3VD`. Vidéos `.zip` sur Google Drive (0,6 à 11 Go). Licence CC BY-NC-SA 4.0, citer l'article.
- Vidéos conseillées (~6,5 Go) : `desc_t4_a` (148 images), `trans_t2_a` (194), `trans_t2_c` (235), `trans_t3_a` (250). Calibration : `cfhq190l_omnidirectional_params.zip`.
- Chaque vidéo : images couleur (seules utilisées) + profondeur, normales, flux, occlusion (inutiles ici) + `pose.txt`.
- Paire = deux images de la même vidéo. **Décision du 28 oct :** les paires seront choisies d'après le **mouvement réel** (distance en mm, angle), pas d'après un écart k fixe : dans `trans_t2_a`, la caméra ne bouge vraiment qu'entre les images 5 et 67 et reste quasi immobile ensuite (~0,02 mm/image), donc un k fixe donnerait surtout des paires sans translation. **Critère fixé le 11 nov :** images clés (≥ 0,25 mm ou ≥ 0,5° depuis la précédente gardée), niveau = distance parcourue 1-3 / 3-6 / 6-12 mm, recouvrement ≥ 30 % (calculé avec la profondeur, plus petit des deux sens). Rotations faibles (médiane 2 à 6° selon le niveau) : les niveaux C3VD et ETH3D ne sont pas équivalents, à dire dans le rapport.
- **Convention de pose :** `pose.txt` contient une ligne par image, 16 nombres séparés par des virgules = matrice 4x4 aplatie **colonne par colonne** (vérifié sur les données et dans le README officiel ; translation aux positions 13 à 15). **Caméra vers monde**, en mm (confirmé par le code de rendu officiel et, sur données réelles, par le test de transfert par la profondeur de l'étape 2b). Pour comparer à `recoverPose` d'OpenCV (caméra 1 vers caméra 2), la vérité terrain est `inv(T2) @ T1` (et non `inv(T1) @ T2`) : **validé le 28 oct** (14,8 px contre 91,9 px d'erreur de transfert). Le test SIFT + estimate.py seul ne tranche pas sur cette vidéo (rotations trop faibles).
- **Calibration :** modèle omnidirectionnel de **Scaramuzza** (forme MATLAB `fisheyeIntrinsics`) : centre (cx, cy), polynôme z = a0 + a2·ρ² + a3·ρ³ + a4·ρ⁴, matrice de déformation [[e, g], [f, 1]]. Champ de vue ~90° vertical, ~125° horizontal. Pas compatible avec `cv2.omnidir` (modèle de Mei). Le dépôt `DurrLab/C3VD` n'a pas de code de correction de distorsion, mais `render/Render.cu` confirme le modèle. Correction prévue : image pinhole 1024 x 1024 px, 90° de champ, f = 512 px (voir `NOTES.md`).
- Limite à signaler : c'est un fantôme, pas du vrai tissu.

### Médical additionnel (optionnel) : C3VDv2 (même endoscope, plus varié)
Noté le 11 nov 2026 d'après la page du projet et l'article ; **rien n'a été téléchargé ni vérifié sur les fichiers**.
- Page : `https://durrlab.github.io/C3VDv2` ; article : arXiv 2506.24074 (Scientific Data, 2025) ; données : Johns Hopkins Research Data Repository, DOI `10.7281/T1/JC64MK` (`https://archive.data.jhu.edu/dataset.xhtml?persistentId=doi:10.7281/T1/JC64MK`). Téléchargement **vidéo par vidéo** possible ; script : `github.com/DurrLab/C3VD/blob/main/utils/jh_dataverse_api_download.sh`. Licence **CC BY 4.0** (plus souple que C3VD v1).
- Contenu : 192 vidéos, 169 371 images. **169 vidéos « registrées »** (67 886 images) avec les mêmes fichiers que v1 : couleur PNG, profondeur TIFF 16 bits (0-100 mm), normales, flux, occlusion, `pose.txt`, `coverage_mesh.obj`, plus une image « diffuse ». 2 formes de côlon (c1, c2), 7 à 8 segments chacune, 4 textures (t1 à t4).
- Versions d'une vidéo : **v1** = côlon propre, trajectoire de référence ; **v2** = côlon propre, autre trajectoire et autres réglages d'image ; **v3** = côlon **avec débris** (mucus, sang, mousse, eau sur l'objectif), **même trajectoire et mêmes réglages que v2** ; v4 = déformation (15 vidéos, pose seulement si la caméra bouge, pas de profondeur). 8 vidéos de dépistage simulé (95 300 images, pose mais pas de profondeur).
- **Pourquoi c'est intéressant pour nous :**
  - même endoscope (Olympus CF-HQ190L) et même taille d'image (1350 x 1080) : chargeur, correction de distorsion et sélection des paires presque réutilisables ;
  - plus de vidéos et de formes : répond à « seulement 4 vidéos du même fantôme » ;
  - mouvements plus rapides et irréguliers : peut-être plus de rotation que dans v1 (rotation médiane 2-6° chez nous), à mesurer ;
  - **paires v2 / v3** : expérience contrôlée « propre contre débris » à trajectoire identique, pour mesurer l'effet des saletés seules.
- **À vérifier avant de s'en servir :**
  - `pose.txt` : la page annonce une matrice 4x4 caméra vers monde écrite **ligne par ligne** (v1 : colonne par colonne) -> refaire le test de transfert par la profondeur ;
  - calibration : nouveau fichier `camera_intrinsics.txt` (modèle « omnidirectionnel ») : même modèle de Scaramuzza et mêmes paramètres que v1 ? même exemplaire de l'endoscope ? inconnu ;
  - noms exacts des vidéos et des segments, tailles des fichiers : voir `C3VDv2_Data_Summary_Sheet_v1.xlsx` (non consulté) ;
  - profil de mouvement réel (phases immobiles, rotations) vidéo par vidéo.
- Idée de sélection (à confirmer avec la liste des vidéos) : quelques vidéos de l'autre forme de côlon et d'autres textures, plus 1 ou 2 paires v2 / v3 du même segment.

### Médical secondaire proposé : EndoSLAM (tissu réel ex vivo)
- Organes de porc ex vivo (côlon, estomac, intestin grêle), 35 sous-ensembles avec pose 6D mesurée par bras robotisé. Données : Mendeley Data `data.mendeley.com/datasets/cd2rtzm23r` ; code : `github.com/CapsuleEndoscope/EndoSLAM`.
- **Non vérifié :** format des poses, calibration, licence, taille. À contrôler avant de s'engager. Noté le 11 nov (d'après l'article) : la partie ex vivo n'a **pas de profondeur** (seulement la pose), donc pas de calcul de recouvrement ni de test de transfert comme sur C3VD. Remplacerait SERV-CT / SCARED et permettrait de comparer fantôme (C3VD) contre tissu réel. Optionnel : seulement s'il reste du temps (étape 6).

### Écartés ou en repli
- SERV-CT / SCARED (stéréo laparoscopique) : la paire est naturelle (calibration stéréo) mais le décalage est toujours le même, presque sans rotation, donc test peu varié ; SCARED demande une inscription (non revérifié). SERV-CT reste le repli.
- Autres idées examinées et non retenues : homographies, dégradations synthétiques, appariement de nuages de points 3D.

## 7. Ce que l'utilisateur implémente / réutilise
- **Réutilisé :** les 4 matchers et leurs poids, OpenCV (matrice essentielle, `recoverPose`).
- **Implémenté :** chargeurs de données (images, K, poses, correction de distorsion) ; sélection de paires par difficulté ; calcul des R et t de vérité terrain ; métriques et script d'évaluation avec réglages identiques ; graphiques et analyse des échecs. Option : écrire soi-même matrice essentielle + RANSAC.
- Le code est écrit avec Claude Code (mode agentique). Vérifier la politique du cours sur l'usage de l'IA et la mentionner dans le rapport si nécessaire.

## 8. Livrables déjà produits
- `proposition_projet.pdf` et `proposition_projet.docx` (français, modifiable) ; `project_proposal.pdf` (anglais). 2 pages, schéma du pipeline, 9 références (écrites de mémoire, **à vérifier**).
- Les versions actuelles contiennent encore : `inv(T1) @ T2` pour C3VD, une « matrice K connue » sans mention de la calibration omnidirectionnelle, et SERV-CT/SCARED comme second jeu médical.
- `docs/plan_code.md` : plan complet du code, étapes et prompts Claude Code.

## 9. À faire / points ouverts
1. Vérifier avec l'utilisateur si la proposition du 10 octobre a été rendue et validée par un instructeur ; sinon contacter un instructeur.
2. Mettre à jour la proposition : convention de pose `inv(T2) @ T1`, calibration omnidirectionnelle de C3VD, EndoSLAM si retenu.
3. ~~Résoudre le téléchargement d'ETH3D.~~ Fait.
4. ~~Télécharger C3VD et vérifier format des poses et calibration~~ (fait, 4 vidéos) ; vérifier EndoSLAM ; option : C3VDv2 (section 6).
5. Écrire et tester le code en suivant les étapes 0 à 8 de `docs/plan_code.md` (section 9). Étapes 0 à 5 faites le 11 nov (runs complets, config figée), étape 6 le 19 nov ; reste le recalcul C3VD sans dérive (voir `NOTES.md`), puis 7 et 8. À dire dans le rapport : la vérité terrain C3VD a un plancher d'environ 2° en direction de translation (voir `NOTES.md`).
6. Vérifier les 9 références ; nombre de paires final = 450 par dataset (à reporter dans la proposition / le rapport).
7. Préparer la présentation (10 min, **le 25 novembre**, slides sur Moodle avant 9 h) : message clé = AUC@10°, taux d'échec, écart de domaine ; puis le rapport (15 pages max, 8 décembre).
8. Confirmer quelle machine (GPU) fait tourner les expériences.

## 10. Historique des décisions
- Design initial (SIFT + LoFTR/RoMa, profondeur par triangulation, Middlebury + SCARED) abandonné : trop long pour 2 pages, sparse/dense peu comparables, métriques en mm non comparables entre datasets, effet de domaine non isolé.
- Nouveau design retenu : **pose relative R et t**, plus simple à présenter, métriques sans échelle et comparables entre datasets.
- 28 octobre : le code sera écrit avec Claude Code, en 11 sessions (plan dans `docs/plan_code.md`).
