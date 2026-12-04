# Project-HDDL
What makes a good augmentation for self supervised learning

## Installation

Python 3.12 recommandé.

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
# Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# Linux / macOS :
source .venv/bin/activate

# 2. Installer PyTorch selon le matériel
#   - CPU uniquement (ex. machine sans GPU NVIDIA) :
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
#   - GPU NVIDIA (CUDA 12.6) :
#     pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu126
#   - Mac Apple Silicon (MPS) : la version PyPI standard suffit
#     pip install torch==2.15.0 torchvision==0.29.2

# 3. Installer le reste des dépendances (versions figées)
pip install -r requirements.txt
```

Télécharger les données (CIFAR-10 ≈ 170 Mo, Flowers-102 ≈ 330 Mo, dans `data/`) :

```bash
python -m src.data
```

Puis ouvrir `notebooks/main.ipynb` pour vérifier le matériel et visualiser les images.
