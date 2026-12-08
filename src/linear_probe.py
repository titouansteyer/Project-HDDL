"""Linear probe : évalue la représentation h (512) d'un encodeur gelé par un classifieur linéaire.

1. Charge l'encodeur d'un run SimCLR (checkpoints/<run>/last.pt), ou un encodeur à poids aléatoires
   (--random-init : référence « plancher », jamais entraîné).
2. Calcule une seule fois h pour les 50 000 images de train et les 10 000 de test, sans augmentation
   (encodeur en mode eval, tête de projection jetée).
3. Standardise h (moyenne et écart-type calculés sur train), puis entraîne un classifieur linéaire
   512 -> 10 avec les labels de train.
4. Donne la précision sur test, et l'écrit dans <dossier du run>/probe.json.

Exemples :
    python -m src.linear_probe --run-name jitter_s0.5
    python -m src.linear_probe --random-init            # écrit dans checkpoints/random_init_seed0/
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import load_dataset
from src.simclr import SimCLR

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--run-name", help="run SimCLR à évaluer (checkpoints/<run-name>/last.pt)")
    which.add_argument("--random-init", action="store_true", help="encodeur à poids aléatoires (référence)")
    p.add_argument("--dataset", choices=["cifar10"], default="cifar10")
    p.add_argument("--resolution", type=int, default=32)
    p.add_argument("--epochs", type=int, default=100, help="epochs du classifieur linéaire")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0, help="seed du classifieur (et de l'encodeur si --random-init)")
    p.add_argument("--workers", type=int, default=10)
    return p.parse_args()


def load_encoder(args):
    """Renvoie (encodeur, dossier de sortie, infos sur l'origine de l'encodeur)."""
    if args.random_init:
        torch.manual_seed(args.seed)
        model = SimCLR()
        out_dir = ROOT / "checkpoints" / f"random_init_seed{args.seed}"
        info = {"source": "random_init", "init_seed": args.seed}
    else:
        out_dir = ROOT / "checkpoints" / args.run_name
        ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        model = SimCLR()
        model.load_state_dict(ckpt["model"])
        info = {"source": "checkpoint", "run_name": args.run_name, "ckpt_step": ckpt["step"],
                "ssl_args": ckpt["args"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    return model.encoder, out_dir, info  # la tête de projection est jetée


@torch.no_grad()
def extract_features(encoder, dataset, device, workers):
    """h pour toutes les images du dataset, dans l'ordre (pas de mélange, pas d'augmentation)."""
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=workers, pin_memory=True)
    feats, labels = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = encoder(x.to(device, non_blocking=True))
        feats.append(h.float())
        labels.append(y.to(device))
    return torch.cat(feats), torch.cat(labels)


def accuracy(clf, x, y, batch=4096):
    with torch.no_grad():
        correct = sum((clf(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
                      for i in range(0, len(x), batch))
    return correct / len(x)


def main():
    args = parse_args()
    device = "cuda"
    t0 = time.perf_counter()

    encoder, out_dir, info = load_encoder(args)
    encoder = encoder.to(device).eval()  # gelé : mode eval (BatchNorm figée) et aucun gradient
    for prm in encoder.parameters():
        prm.requires_grad = False

    # Transformation de base de src/data.py : 32x32 -> tenseur [0, 1], aucune augmentation
    train = load_dataset(args.dataset, "train", resolution=args.resolution)
    test = load_dataset(args.dataset, "test", resolution=args.resolution)
    h_train, y_train = extract_features(encoder, train, device, args.workers)
    h_test, y_test = extract_features(encoder, test, device, args.workers)
    t_feat = time.perf_counter() - t0
    print(f"Features : train {tuple(h_train.shape)}, test {tuple(h_test.shape)} ({t_feat:.0f} s)")

    # Standardisation avec les statistiques de train seulement
    mean, std = h_train.mean(0), h_train.std(0) + 1e-6
    h_train, h_test = (h_train - mean) / std, (h_test - mean) / std

    torch.manual_seed(args.seed)
    clf = nn.Linear(h_train.shape[1], 10).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n = len(h_train)
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = F.cross_entropy(clf(h_train[idx]), y_train[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:4d}  perte {total / n:.4f}  précision train {accuracy(clf, h_train, y_train):.4f}")

    train_acc, test_acc = accuracy(clf, h_train, y_train), accuracy(clf, h_test, y_test)
    result = {**info, "train_acc": train_acc, "test_acc": test_acc,
              "probe_args": vars(args), "time_s": round(time.perf_counter() - t0, 1)}
    (out_dir / "probe.json").write_text(json.dumps(result, indent=2))
    print(f"\nPrécision linéaire : train {train_acc:.4f} | TEST {test_acc:.4f}  -> {out_dir / 'probe.json'}")


if __name__ == "__main__":
    main()
