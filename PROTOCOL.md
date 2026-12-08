# Protocole expérimental

Question du cours : *What makes a good augmentation for self-supervised learning?*
Axe actuel (depuis le 07/12/2026) : sur **CIFAR-10 seul**, tester une augmentation puis plusieurs, mesurer leur effet sur un modèle SimCLR et comprendre pourquoi elles l'améliorent ou non.
Axe initial, mis de côté : effet de la force du color jitter selon le type d'images (CIFAR-10 vs Flowers-102), voir §6.

Ce document ne contient que ce qui est fait ou décidé, puis l'étape suivante. Le reste sera ajouté au fur et à mesure.
(L'ancienne version complète est dans l'historique git, commit `3a53be3`.)

## 0. Principe de la méthode (rappel)

**Le SSL n'apprend pas à classer.** Pendant le pré-entraînement, le modèle ne voit aucun label et ne sait pas qu'il existe des classes. Il apprend une **représentation** : chaque image devient un vecteur `h` de 512 nombres (sortie du ResNet-18). C'est l'espace de représentation, ou espace latent.

**Les 2 vues.** À chaque lecture d'une image, on lui applique deux fois des augmentations aléatoires : on obtient deux versions différentes de la même photo, les **vues** (paire positive). Elles sont retirées au hasard à chaque epoch.

**Pré-entraînement SimCLR (sans labels)** :
batch de 256 images → 2 vues chacune = 512 images → ResNet-18 → `h` (512) → tête de projection MLP → `z` (128) → perte NT-Xent : rapprocher les `z` des deux vues d'une même image, les éloigner des 510 autres vues du batch.

**Évaluation (avec labels) : linear probe.** On jette la tête de projection et on gèle le ResNet. Chaque image, sans augmentation, donne son `h`. On entraîne un classifieur linéaire 512 → 10 sur les labels de train, puis on mesure la précision sur test. Une bonne précision signifie que, dans l'espace de représentation, les images d'une même classe sont déjà regroupées.

**Rôle des augmentations (lien avec la question).** Les deux vues doivent avoir la même représentation : l'augmentation dit donc au modèle **ce qu'il doit ignorer** (par ex. le color jitter → la couleur exacte). Une bonne augmentation fait ignorer ce qui est inutile pour reconnaître la classe. Une mauvaise n'oblige à rien, ou efface ce qui compte.

## 1. Fait : environnement et données

**Machine** : PC de l'INSA, GPU NVIDIA RTX 2000 Ada Generation (16 Go), driver 595.99 (CUDA 13.2).

**Environnement** : Python 3.13.9, `torch 2.15.0+cu132`, `torchvision 0.29.2+cu132`, puis `requirements.txt` (versions figées).
PyTorch s'installe depuis l'index `https://download.pytorch.org/whl/cu132` (torch 2.15.0 n'existe pas sur l'index `cu126`).

**Données** (`python -m src.data`, dans `data/`, ignoré par git) :

| Dataset | Splits officiels |
|---|---|
| CIFAR-10 | train 50 000, test 10 000 |
| Flowers-102 | train 1 020, val 1 020, test 6 149 |

## 2. Fait : mesure du temps de calcul

ResNet-18, CIFAR-10 train, batch 256, fp32, un pas = forward + backward + SGD.

**Epoch supervisée, 32×32, données réelles :**

| Encodeur | Temps / epoch |
|---|---|
| ResNet-18 torchvision standard | 2,8 s |
| ResNet-18 variante CIFAR (conv1 3×3 stride 1, sans max-pool) | 25,8 s |

Le temps est limité par le GPU, pas par le chargement des données (ici sans augmentation).

**Epoch SimCLR (2 vues par image), variante CIFAR, données synthétiques, GPU seul :**

| Résolution | Batch | fp32 | bf16 (AMP) |
|---|---|---|---|
| 32×32 | 256 | 51 s, 2,4 Go | 28 s, 1,3 Go |
| 32×32 | 512 | 51 s, 4,7 Go | 27 s, 2,5 Go |
| 64×64 | 256 | 201 s, 9,3 Go | 108 s, 4,7 Go |
| 64×64 | 512 | ne tient pas en mémoire (16 Go) | 107 s, 9,3 Go |

Ces temps n'incluent pas le coût des augmentations sur CPU.

## 3. Décidé (remplacé par §7) : images en 64×64

*Ne s'applique plus : sur CIFAR-10 seul, on reste en 32×32 (§7).*

Les deux datasets sont utilisés en **64×64** (même résolution pour les deux, pour que seule la nature des images change).
- Flowers-102 : côté court redimensionné à 64, puis center crop.
- CIFAR-10 : images natives en 32×32, donc agrandies à 64×64 (pas d'information ajoutée).

Conséquence mesurée : une epoch coûte environ 4× plus qu'en 32×32.

## 4. Fait : script d'entraînement SimCLR et run de test

**Choix décidés** (identiques pour tous les runs) :
- batch **256**, précision **bf16** (autocast : calculs lourds en bf16, poids et mises à jour Adam en fp32, perte calculée en fp32) ;
- encodeur ResNet-18 variante CIFAR (sortie 512), tête de projection MLP 512 → 512 → 128 ;
- perte NT-Xent, température τ = 0,5 ;
- optimiseur Adam, lr 3e-4, weight decay 1e-6, sans schedule.

**Code** : `src/simclr.py` (modèle, perte, augmentations), `src/train_simclr.py` (entraînement).
Checkpoint tous les 100 pas dans `checkpoints/<run>/last.pt` (ignoré par git) ; relancer la même commande reprend le run.
À la reprise, l'ordre des données n'est pas identique bit à bit à un run ininterrompu.

**Run de test** : `python -m src.train_simclr --dataset cifar10 --steps 300 --run-name test_cifar10`
(CIFAR-10 train complet, 300 pas ≈ 1,5 epoch, augmentations SimCLR standard : crop scale 0,08–1, flip, color jitter s = 0,5 p = 0,8, grayscale p = 0,2).

| Mesure | Résultat | Référence §2 |
|---|---|---|
| Perte NT-Xent | 5,73 (pas 10) → ≈ 5,1–5,2 (pas 280–300) | hasard : ln(511) ≈ 6,24 |
| Temps / pas | ≈ 0,57 s (≈ 111 s / epoch de 195 pas) | 108 s / epoch |
| Mémoire GPU max | 5,1 Go | 4,7 Go |
| Attente des données | ≈ 0 s : limité par le GPU | |

Reprise testée (copie du run, pas 300 → 320) : la perte reprend à ≈ 5,15.
Ce run ne sert qu'à vérifier le code : ses augmentations ne correspondent pas aux choix du §5.

## 5. Décidé : augmentations (première expérience)

**Rôle de s et de p (rappel).** Le color jitter modifie à la fois la luminosité, le contraste, la saturation et la teinte, dans un ordre tiré au hasard. Pour chaque vue, un facteur est tiré au hasard pour chacune de ces quatre composantes. **s** (force) est **fixé par nous pour tout un run**. Il règle la largeur de l'intervalle de tirage : avec `ColorJitter(0.8s, 0.8s, 0.8s, 0.2s)`, les facteurs de luminosité, contraste et saturation sont tirés dans [1 − 0,8s ; 1 + 0,8s] (1 = inchangé) et la teinte est décalée d'au plus ±0,2s. Par exemple, s = 0,5 donne [0,6 ; 1,4] et s = 1,0 donne [0,2 ; 1,8]. s est donc une intensité **maximale**, pas l'intensité appliquée. **p** est la probabilité d'appliquer le color jitter à une vue : avec p < 1, certaines vues gardent leurs couleurs d'origine. Pour comparaison, le TP DINO utilisait `ColorJitter(0.4, 0.4, 0.2, 0.1)` avec p = 0,8, soit presque s = 0,5 (saturation plus faible), combiné avec crop, flip, grayscale, flou et solarisation.

- **Une seule augmentation : le color jitter**, appliqué à chaque vue (**p = 1**), sans crop, flip ni grayscale.
  Raison de p = 1 : avec p = 0,8, 4 % des paires ont deux vues identiques et 32 % une seule vue modifiée ; s ne serait plus la seule variable.
- Paramétrisation SimCLR : `ColorJitter(0.8s, 0.8s, 0.8s, 0.2s)`. **Quatre forces : s ∈ {0,25 ; 0,5 ; 1,0 ; 1,5}** (décidé le 08/12/2026, remplace les deux valeurs 0,5 et 1,0).
  s = 0 exclu : sans autre augmentation, les deux vues seraient identiques.

  | s | Luminosité, contraste, saturation | Teinte |
  |---|---|---|
  | 0,25 | [0,8 ; 1,2] | ±0,05 |
  | 0,5 | [0,6 ; 1,4] | ±0,1 |
  | 1,0 | [0,2 ; 1,8] | ±0,2 |
  | 1,5 | [0 ; 2,2] (borne basse ramenée à 0 par torchvision : vues noires ou grises possibles) | ±0,3 |

- **Un run indépendant par valeur de s** : chaque run part d'un ResNet-18 neuf, s'entraîne sur les 50 000 images avec s fixé du début à la fin, puis est évalué par linear probe. Tous les autres réglages sont identiques (epochs, batch, seed, optimiseur), pour que **s soit la seule différence**. Mélanger plusieurs s dans un même run ne donnerait qu'un seul modèle et ne permettrait pas de comparer.
- But : tracer la précision du linear probe en fonction de s. Hypothèse (InfoMin, Tian et al. 2020) : courbe en cloche. Un s trop faible laisse le modèle associer les vues par leurs couleurs. Un s trop fort efface l'information de couleur, qui peut être utile à la classe (grenouilles vertes, fonds bleus).
- Coût mesuré (`notebooks/timing.ipynb`, ≈ 29 s / epoch) : 4 runs ≈ 3 h 15 à 100 epochs, ≈ 6 h 30 à 200 epochs.
- Ensuite : ajouter une deuxième augmentation et voir comment l'effet change.
- Attendu : avec le color jitter seul, les vues ont la même géométrie, le modèle risque d'apprendre peu. Prévoir une référence « linear probe sur ResNet-18 à poids aléatoires » pour le vérifier.

Ces choix ont été faits avant le passage à CIFAR-10 seul (§6) ; ils restent valables pour CIFAR-10.

## 6. Changement d'axe : CIFAR-10 seul, Flowers-102 mis de côté

**Décision (07/12/2026)** : on travaille pour l'instant uniquement sur CIFAR-10, pour éviter le problème de taille de Flowers-102. Flowers sera éventuellement repris plus tard.

**Le problème rencontré avec Flowers-102** (gardé pour mémoire) :
- split officiel : train 1 020 (10 images/classe), val 1 020, test 6 149 (le reste) ; 1 020 images est trop peu pour SimCLR ;
- comparer 50 000 images CIFAR à 1 020 images Flowers mélange deux effets : sur un petit dataset, les augmentations servent surtout à limiter le sur-apprentissage, donc l'effet de s ne viendrait plus seulement de la couleur ;
- avec batch 256 : 3 pas / epoch, 252 images (25 %) jetées par epoch.

**Options discutées, non tranchées** (à reprendre si on revient à Flowers) :
- A + B : SSL sur Flowers train + val + test **sans labels** (8 189 images, cadre transductif : l'encodeur voit les images de test, à signaler comme limite) et sous-ensemble CIFAR-10 train de même taille (819 / classe), même nombre de pas ; linear probe sur le split officiel ;
- SSL sur Flowers train + val (2 040 images) et CIFAR réduit à la même taille ;
- remplacer Flowers par un dataset plus grand où la couleur est liée à la classe, par ex. GTSRB (panneaux, ≈ 26 600 images train) ;
- CIFAR réduit à ≈ 1 024 images : jugé trop petit pour SimCLR.

## 7. Fait : résolution 32×32 et exploration des augmentations

**Décision provisoire (08/12/2026)** : on reste en **32×32** natif pour l'instant. Le passage en 64×64 (§3) servait à avoir la même résolution que Flowers, qui est mis de côté. En 32×32, une epoch coûte environ 4× moins (§2).

**Notebook `notebooks/main.ipynb`** : visualisation de CIFAR-10 (images par classe) et de chaque augmentation en 32×32 : crop (`RandomResizedCrop`, plusieurs `scale`), flip, color jitter (chaque composante à valeur fixe, puis aléatoire pour s = 0,25 / 0,5 / 1,0), niveaux de gris, flou gaussien (pour comparaison), pipeline SimCLR complet et paires de vues.
Remarque : en 32×32, le crop SimCLR standard (`scale` min 0,08) peut ne garder qu'une zone d'environ 9×9 pixels.

## 8. Décidé : réglages de la première expérience (08/12/2026)

- **Pré-entraînement** sur CIFAR-10 train complet (**50 000 images**, sans labels).
- **1 seed** (seed 0) pour l'instant. On en ajoutera si deux valeurs de s donnent des précisions trop proches.
- **100 epochs** par run (19 500 pas de batch 256), pour l'instant : ≈ 48 min par run, ≈ 3 h 15 pour les 4 valeurs de s. Passer à 200 epochs si les résultats sont flous.
- **Évaluation par linear probe** (`src/linear_probe.py`) :
  - encodeur gelé (mode eval, tête de projection jetée) ;
  - h (512) calculé une seule fois pour les 50 000 images de train et les 10 000 de test, sans augmentation ;
  - h standardisé (moyenne et écart-type de train) ;
  - classifieur linéaire 512 → 10, Adam lr 1e-3, batch 256, 100 epochs, sans weight decay ;
  - résultat : précision sur test, écrite dans `checkpoints/<run>/probe.json`. Environ 17 s par évaluation.
- **Référence plancher** : le même linear probe sur un ResNet-18 à poids aléatoires (seed 0), jamais entraîné. Un run SimCLR qui ne fait pas mieux n'a rien appris d'utile.

## 9. Fait : code de la première expérience et tests (08/12/2026)

**Code** :
- `src/simclr.py` : `jitter_augment(s)` (color jitter seul, p = 1) ; `TwoViews(..., augment="jitter" | "simclr")` ; résolution par défaut 32.
- `src/train_simclr.py` : options `--augment {jitter, simclr}` (obligatoire), `--epochs` (au lieu de `--steps`, converti en pas), `--resolution` 32 par défaut. À la reprise d'un run, le script refuse de continuer si les réglages (s, augmentation, lr…) diffèrent de ceux enregistrés dans `config.json`.
- `src/linear_probe.py` : linear probe ci-dessus, sur un run (`--run-name`) ou sur un encodeur aléatoire (`--random-init`).

**Tests** (vérification du code seulement, pas des résultats) :

| Encodeur | Précision linéaire train | **Précision test** |
|---|---|---|
| ResNet-18 aléatoire (référence plancher) | 48,8 % | **45,6 %** |
| Run de test `test_jitter` : jitter s = 0,5, 100 pas (≈ 0,5 epoch) | 50,1 % | **48,4 %** |

- Le run de test : perte 5,09 (pas 10) → 4,45 (pas 100), 0,147 s/pas, 1,45 Go : identique à `notebooks/timing.ipynb`.
- Le plancher aléatoire est élevé (45,6 %, contre 10 % pour le hasard) : un ResNet non entraîné donne déjà des features en partie utiles. Les runs SimCLR devront être comparés à ce plancher, pas à 10 %.

## 10. À faire

Le code est prêt et testé (§9) ; rien n'a encore été lancé.

- [ ] **Lancer les 4 runs** (s = 0,25 ; 0,5 ; 1,0 ; 1,5), avec le script `scripts/run_jitter.sh` : référence aléatoire, puis pour chaque s l'entraînement (100 epochs, ≈ 48 min) et le linear probe (≈ 17 s), puis le récapitulatif des précisions. Total ≈ 3 h 15.

  ```bash
  cd Project-HDDL                                                          # racine du projet, avec le Python qui a torch
  nohup bash scripts/run_jitter.sh > checkpoints/run_jitter.log 2>&1 &     # les 4 valeurs (continue si on ferme le terminal)
  tail -f checkpoints/run_jitter.log                                       # suivre ; Ctrl+C arrête l'affichage, pas le run
  ```

  Une seule valeur : `bash scripts/run_jitter.sh 0.5` (on peut faire les runs un par un, quand on a ≈ 50 min).
  Si c'est interrompu : relancer la même commande, chaque run reprend à son dernier checkpoint (toutes les 100 étapes) ; un run terminé n'est pas refait.
- [ ] **Analyser** : dans un notebook, tracer la précision test en fonction de s, avec la référence aléatoire (45,6 %) en ligne horizontale. Courbe en cloche ou non ? Pourquoi ?
- [ ] **Si les résultats sont flous** (précisions trop proches) : passer à 200 epochs ou ajouter des seeds (§8).
- [ ] **Ensuite** : choisir la deuxième augmentation à ajouter au color jitter (probablement le crop) et refaire la comparaison.
