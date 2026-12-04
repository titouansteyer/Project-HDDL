"""Téléchargement et chargement de CIFAR-10 et Flowers-102.

Ce module ne fait QUE charger les données à une résolution donnée.
Aucune augmentation SSL ni aucun choix de split n'est fait ici :
ces choix relèvent du protocole (PROTOCOL.md) et seront ajoutés plus tard.
"""

from pathlib import Path

from torchvision import datasets, transforms

# Dossier des données : <racine du projet>/data (ignoré par git)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def base_transform(resolution: int):
    """Transformation minimale : redimensionne puis convertit en tenseur [0, 1].

    Resize(resolution) met le côté court à `resolution` en gardant le ratio,
    puis CenterCrop donne une image carrée resolution x resolution.
    Pour CIFAR-10 en 32x32, c'est l'identité (à la conversion en tenseur près).
    """
    return transforms.Compose([
        transforms.Resize(resolution),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
    ])


def load_cifar10(split: str = "train", resolution: int = 32, transform=None, download: bool = True):
    """Charge CIFAR-10. split ∈ {"train", "test"} (splits officiels)."""
    if split not in ("train", "test"):
        raise ValueError(f"split CIFAR-10 inconnu : {split}")
    if transform is None:
        transform = base_transform(resolution)
    return datasets.CIFAR10(
        root=DATA_DIR,
        train=(split == "train"),
        transform=transform,
        download=download,
    )


def load_flowers102(split: str = "train", resolution: int = 32, transform=None, download: bool = True):
    """Charge Flowers-102. split ∈ {"train", "val", "test"} (splits officiels)."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split Flowers-102 inconnu : {split}")
    if transform is None:
        transform = base_transform(resolution)
    return datasets.Flowers102(
        root=DATA_DIR,
        split=split,
        transform=transform,
        download=download,
    )


def load_dataset(name: str, split: str = "train", resolution: int = 32, transform=None, download: bool = True):
    """Point d'entrée unique : name ∈ {"cifar10", "flowers102"}."""
    loaders = {"cifar10": load_cifar10, "flowers102": load_flowers102}
    if name not in loaders:
        raise ValueError(f"dataset inconnu : {name} (attendu : {list(loaders)})")
    return loaders[name](split=split, resolution=resolution, transform=transform, download=download)


if __name__ == "__main__":
    # Usage : python -m src.data  -> télécharge tout et affiche les tailles
    for name, splits in [("cifar10", ["train", "test"]), ("flowers102", ["train", "val", "test"])]:
        for split in splits:
            ds = load_dataset(name, split)
            print(f"{name:10s} {split:5s} : {len(ds):6d} images")
