# Project-HDDL
What makes a good augmentation for self supervised learning

Pré-entraînement **SimCLR** (ResNet-18 variante CIFAR) sur **CIFAR-10 en 32×32**, sans labels, puis évaluation de la représentation par **linear probe**.
Première expérience : le color jitter seul, à quatre forces s ∈ {0,25 ; 0,5 ; 1,0 ; 1,5}.
Décisions, mesures et étapes suivantes : voir [`PROTOCOL.md`](PROTOCOL.md).

## Installation

Python 3.12 ou 3.13 (testé avec 3.13.9).

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
# Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# Linux / macOS :
source .venv/bin/activate

# 2. Installer PyTorch selon le matériel
#   - GPU NVIDIA (CUDA 13.2, machine utilisée pour les runs) :
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
#   - CPU uniquement (ex. machine sans GPU NVIDIA) :
#     pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
#   - Mac Apple Silicon (MPS) : la version PyPI standard suffit
#     pip install torch==2.15.0 torchvision==0.29.2
# (torch 2.15.0 n'existe pas sur l'index cu126.)

# 3. Installer le reste des dépendances (versions figées)
pip install -r requirements.txt
```

Télécharger les données dans `data/` (CIFAR-10 ≈ 170 Mo ; la commande télécharge aussi Flowers-102, ≈ 330 Mo, mis de côté pour l'instant) :

```bash
python -m src.data
```

L'entraînement et le linear probe demandent un GPU NVIDIA (CUDA).

## Organisation

| Fichier | Rôle |
|---|---|
| `src/data.py` | chargement de CIFAR-10 (et Flowers-102) |
| `src/simclr.py` | modèle (ResNet-18 variante CIFAR + tête de projection), perte NT-Xent, augmentations (`jitter` : color jitter seul ; `simclr` : pipeline SimCLR standard) |
| `src/train_simclr.py` | entraînement SimCLR, checkpoint et reprise automatique (`checkpoints/<run>/`) |
| `src/linear_probe.py` | linear probe : encodeur gelé, classifieur linéaire entraîné avec les labels, précision sur test |
| `scripts/run_jitter.sh` | lance la première expérience : un run par valeur de s, puis son linear probe |
| `notebooks/main.ipynb` | visualisation des images et des augmentations |
| `notebooks/timing.ipynb` | estimation du temps d'entraînement (≈ 29 s / epoch sur RTX 2000 Ada) |

## Lancer la première expérience

Depuis la racine du projet (≈ 48 min par valeur de s, ≈ 3 h 15 pour les quatre) :

```bash
nohup bash scripts/run_jitter.sh > checkpoints/run_jitter.log 2>&1 &   # les 4 valeurs de s
tail -f checkpoints/run_jitter.log                                        # suivre l'avancement
bash scripts/run_jitter.sh 0.5                                            # une seule valeur
```

Si un run est interrompu, relancer la même commande : il reprend à son dernier checkpoint.
Les commandes séparées, pour un run à la main :

```bash
python -m src.train_simclr --dataset cifar10 --augment jitter --jitter-s 0.5 --epochs 100 --run-name jitter_s0.5
python -m src.linear_probe --run-name jitter_s0.5
python -m src.linear_probe --random-init          # référence : ResNet-18 à poids aléatoires
```
