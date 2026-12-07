# Protocole expérimental

Question du cours : *What makes a good augmentation for self-supervised learning?*
Axe actuel (depuis le 07/12/2026) : sur **CIFAR-10 seul**, tester une augmentation puis plusieurs, mesurer leur effet sur un modèle SimCLR et comprendre pourquoi elles l'améliorent ou non.
Axe initial, mis de côté : effet de la force du color jitter selon le type d'images (CIFAR-10 vs Flowers-102), voir §6.

Ce document ne contient que ce qui est fait ou décidé, puis l'étape suivante. Le reste sera ajouté au fur et à mesure.
(L'ancienne version complète est dans l'historique git, commit `3a53be3`.)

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

## 3. Décidé : images en 64×64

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

- **Une seule augmentation : le color jitter**, appliqué à chaque vue (**p = 1**), sans crop, flip ni grayscale.
  Raison de p = 1 : avec p = 0,8, 4 % des paires ont deux vues identiques et 32 % une seule vue modifiée ; s ne serait plus la seule variable.
- Paramétrisation SimCLR : `ColorJitter(0.8s, 0.8s, 0.8s, 0.2s)`. Deux forces : **s = 0,5 et s = 1,0**.
  s = 0 exclu : sans autre augmentation, les deux vues seraient identiques.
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

## 7. Étape suivante

**À décider**, maintenant que seul CIFAR-10 est utilisé :
- **résolution** : le passage en 64×64 (§3) servait à avoir la même résolution que Flowers. Sur CIFAR-10 seul, rester en 32×32 natif rend chaque epoch ≈ 4× moins chère (§2) ;
- **images de pré-entraînement** : CIFAR-10 train complet (50 000) ?
- **durée** des runs (nombre de pas ou d'epochs) et **nombre de seeds** ;
- **évaluation** : linear probe (encodeur gelé, classifieur linéaire entraîné avec les labels sur train, précision sur test) à préciser ;
- **liste et ordre des augmentations** à tester après le color jitter.

**À faire** dans le code : remplacer les augmentations de `src/simclr.py` par le color jitter seul (p = 1, s en paramètre), puis refaire un court run de test pour vérifier que la perte baisse.
