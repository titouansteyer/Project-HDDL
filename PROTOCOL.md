# Protocole expérimental — Expérience 1 : force du color jitter

> Premier jet, à relire. Les points marqués **[À DÉCIDER]** demandent un choix du groupe.

## 1. Question

Question générale du cours : *What makes a good augmentation for self-supervised learning?*

Sous-question : **la performance d'un modèle SSL (SimCLR) dépend-elle de la force du color jitter, et cette dépendance change-t-elle selon le type d'images ?**

## 2. Hypothèse et critère de réfutation

**Hypothèse H.** Le color jitter apprend au modèle à ignorer la couleur. C'est utile quand la couleur n'aide pas à classer et nuisible quand elle aide. On attend donc une force optimale **élevée sur CIFAR-10** (classes définies surtout par la forme) et **faible sur Flowers-102** (classes très liées à la couleur).

**Définitions opérationnelles.**
- *Performance* : précision du linear probe sur le test (§6), moyenne sur 3 seeds.
- *Force optimale* `s*_D` : valeur de la grille qui maximise la performance moyenne sur le dataset D.
- *Interaction* (fixée avant les expériences) :
  `I = [acc_C(1.0) − acc_C(0.25)] − [acc_F(1.0) − acc_F(0.25)]`
  où `acc_C` = CIFAR-10 et `acc_F` = Flowers-102. H prédit `I > 0`.

**Critère de décision.**
- **H soutenue** si `s*_C > s*_F` **et** l'intervalle de confiance à 95 % de `I` (bootstrap sur les seeds appariées) exclut 0 avec `I > 0`.
- **H réfutée** si `s*_C = s*_F`, ou si `I ≤ 0` avec un IC qui exclut 0 du mauvais côté.
- **Non concluant** sinon (effet dans le bruit). Ce cas sera rapporté tel quel.

**Contrôle de la prémisse « la couleur est utile sur Flowers, peu sur CIFAR ».** Elle est vérifiée indépendamment du SSL (§7, contrôle C3). Si elle est fausse, H n'est pas testée correctement et on le dira.

## 3. Données

| | CIFAR-10 | Flowers-102 |
|---|---|---|
| Classes | 10 | 102 |
| Résolution utilisée | 32×32 | 32×32 (redimensionné, côté court puis center crop) **[À DÉCIDER : 32 ou 64 pour les deux]** |
| Pré-entraînement SSL (sans labels) | train (50 000) | voir ci-dessous |
| Linear probe : entraînement / validation / test | 45 000 / 5 000 (pris dans train) / test officiel 10 000 | voir ci-dessous |

**Flowers-102** : le split officiel est inhabituel (train 1 020, val 1 020, test 6 149). Pré-entraîner SimCLR sur 1 020 images est trop peu. **[À DÉCIDER]** Proposition : SSL sur train + val + test **sans labels** (8 189 images, cadre transductif, à mentionner comme limite), puis probe entraîné sur train, réglé sur val, évalué sur test. Alternative plus stricte : SSL sur train + val seulement (2 040 images).

Même résolution pour les deux datasets afin que seule la nature des images change.

## 4. Modèle et entraînement SSL

- Méthode : SimCLR, perte NT-Xent, température τ = 0.5.
- Encodeur : ResNet-18 adapté aux petites images (conv1 3×3 stride 1, pas de max-pool), sortie 512.
- Tête de projection : MLP 512 → 2048 → 128 (ReLU + BatchNorm), jetée après le pré-entraînement.
- Optimiseur : SGD momentum 0.9, lr = 0.06 × batch/256, weight decay 5e-4, cosine decay, sans warmup.
- Batch : 512 (256 si la mémoire GPU ne suffit pas, alors identique pour tous les runs).
- Durée : **nombre de pas d'optimisation identique pour les deux datasets**, fixé sur CIFAR-10 à 50 epochs (≈ 4 900 pas avec batch 512). Sur Flowers cela fait plus d'epochs, ce qui est voulu : on égalise le calcul, pas les epochs.
- Pas d'early stopping : on évalue le dernier checkpoint.

Tous ces hyperparamètres sont **identiques pour tous les runs**. Seule la force `s` varie.

## 5. Augmentations

**Augmentations de base (fixes, tous runs)** :
1. `RandomResizedCrop(32, scale=(0.2, 1.0))`
2. `RandomHorizontalFlip(p=0.5)`

Pas de flou gaussien (peu pertinent à 32×32). **Pas de `RandomGrayscale`** : c'est aussi une augmentation de couleur, la garder mélangerait deux effets. **[À DÉCIDER]** si on préfère la garder fixe à p=0.2 comme dans SimCLR.

**Variable étudiée : color jitter de force `s`**, paramétrisation SimCLR :
`RandomApply([ColorJitter(brightness=0.8s, contrast=0.8s, saturation=0.8s, hue=0.2s)], p=0.8)`

**Grille** : `s ∈ {0, 0.25, 0.5, 1.0, 1.5}`. `s = 0` désactive le jitter. `s = 1.0` est la valeur par défaut de SimCLR.

## 6. Évaluation

- Encodeur gelé, features 512 après global average pooling, images de test **sans augmentation** (seulement redimensionnement + normalisation).
- Linear probe : régression logistique multinomiale sur les features (pré-calculées une fois), régularisation L2 choisie sur la validation parmi une grille fixe {1e-6 … 1e-2}, puis ré-entraînée sur train + val.
- Métrique principale :
  - CIFAR-10 : précision top-1.
  - Flowers-102 : précision moyenne par classe (métrique standard, le test est déséquilibré).
- Métrique secondaire : précision du probe sur les images de test **converties en niveaux de gris**, pour mesurer à quel point le modèle s'appuie sur la couleur.

## 7. Baselines et contrôles

| Id | Contrôle | Rôle |
|---|---|---|
| C1 | `s = 0` (pas de jitter) | Référence de la courbe |
| C2 | Linear probe sur ResNet-18 à poids aléatoires | Plancher : ce que le SSL apporte réellement |
| C3 | Régression logistique sur histogramme couleur (HSV, 8×8×8 bins) | Vérifie la prémisse : la couleur seule doit prédire bien mieux sur Flowers que sur CIFAR |
| C4 | Écart probe couleur vs niveaux de gris (§6) en fonction de `s` | Mécanisme : le jitter doit réduire la dépendance à la couleur |

Équité : mêmes seeds, mêmes pas d'optimisation, même code, même probe pour toutes les conditions.

## 8. Seeds et incertitudes

- 3 seeds {0, 1, 2} par condition. La seed fixe l'initialisation, l'ordre des données et le tirage des augmentations. Les seeds sont **appariées** entre valeurs de `s`.
- Rapport : moyenne ± écart-type, IC 95 % par bootstrap sur les seeds pour `I` et pour les différences entre `s`.
- Limite assumée : 3 seeds donnent des IC larges. Si le budget le permet, ajouter 2 seeds aux valeurs de `s` proches des optimums.

## 9. Budget

Nombre de runs SSL : 2 datasets × 5 forces × 3 seeds = **30 runs**.

**Étape 0 (avant tout) : mesurer le temps d'un epoch CIFAR-10** sur le GPU disponible et noter le modèle de GPU. Estimation grossière, à vérifier : 30 à 60 min par run sur un GPU type T4, soit 15 à 30 GPU-heures au total.

Si le budget est dépassé, réduire dans cet ordre :
1. 30 epochs au lieu de 50 (même réduction pour tous les runs) ;
2. retirer `s = 1.5` ;
3. lancer 2 seeds partout, puis la 3e seulement si le temps le permet.

Toute réduction est notée dans le README et l'executive summary.

## 10. Reproductibilité

- Un fichier de config par run (dataset, `s`, seed, hyperparamètres) ; un script unique `train_ssl.py --config …` et un script `eval_probe.py`.
- Chaque run enregistre : config, hash du commit, version des librairies, GPU, logs de perte, précision finale.
- Résultats agrégés dans un `results.csv` (une ligne par run) ; les figures sont générées uniquement à partir de ce fichier.
- Environnement : `requirements.txt` avec versions fixées.

## 11. Expérience 2 (à venir) : force du crop

Même protocole, en remplaçant la variable étudiée par l'échelle minimale du `RandomResizedCrop` (par ex. `scale_min ∈ {0.08, 0.2, 0.5, 1.0}`), color jitter fixé à une valeur commune. Hypothèse et critère de réfutation à rédiger sur le même modèle que le §2.
