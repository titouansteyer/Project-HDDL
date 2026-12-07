"""Composants SimCLR : encodeur, tête de projection, perte NT-Xent, augmentations.

Choix fixés (PROTOCOL.md) :
- encodeur ResNet-18 variante CIFAR (conv1 3x3 stride 1, sans max-pool), sortie 512 ;
- tête de projection MLP 512 -> 512 -> 128 ;
- perte NT-Xent, température tau = 0,5 ;
- augmentations SimCLR standard, sans flou ; la force s du color jitter est un paramètre.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet18


def cifar_resnet18() -> nn.Module:
    """ResNet-18 variante CIFAR, sans couche de classification (sortie : 512)."""
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Identity()
    return net


class SimCLR(nn.Module):
    def __init__(self, feat_dim: int = 512, hidden_dim: int = 512, proj_dim: int = 128):
        super().__init__()
        self.encoder = cifar_resnet18()
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x):
        return self.projector(self.encoder(x))


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """Perte NT-Xent (SimCLR) sur 2N vues ; calculée en fp32."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    sim = z @ z.T / tau
    sim.fill_diagonal_(float("-inf"))  # exclut la paire (i, i)
    # la vue positive de i est i + n (et inversement)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


def simclr_augment(resolution: int = 64, s: float = 0.5):
    """Augmentation SimCLR standard pour une vue (entrée : image PIL déjà en resolution x resolution)."""
    return transforms.Compose([
        transforms.RandomResizedCrop(resolution, scale=(0.08, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
    ])


class TwoViews:
    """Ramène l'image à resolution x resolution (§3 du protocole), puis en tire deux vues augmentées."""

    def __init__(self, resolution: int, s: float):
        self.base = transforms.Compose([transforms.Resize(resolution), transforms.CenterCrop(resolution)])
        self.augment = simclr_augment(resolution, s)

    def __call__(self, img):
        img = self.base(img)
        return self.augment(img), self.augment(img)
