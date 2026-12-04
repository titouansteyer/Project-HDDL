# Protocole expérimental

Question du cours : *What makes a good augmentation for self-supervised learning?*
Sous-question visée : l'effet de la force du **color jitter** sur un modèle SimCLR, selon le type d'images (CIFAR-10 vs Flowers-102).

Ce document ne contient que ce qui est fait ou décidé, puis l'étape suivante. Le reste sera ajouté au fur et à mesure.
(L'ancienne version complète est dans l'historique git, commit `39e57a5`.)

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

## 4. Étape suivante : entraînement SimCLR et run de test

Écrire le script d'entraînement SimCLR et le lancer sur **un seul run court** (quelques centaines de pas, 64×64) pour vérifier que :
- la perte diminue ;
- la mémoire GPU tient ;
- le temps réel par pas, augmentations comprises, est proche de la mesure du §2.

Le script sauvegarde un checkpoint régulièrement, pour pouvoir reprendre un run interrompu (les runs sont indépendants et peuvent être lancés sur plusieurs séances).

**À décider pour cette étape :** batch (256 ou 512) et précision (fp32 ou bf16), en sachant que batch 512 en 64×64 impose bf16. Le choix sera le même pour tous les runs.
