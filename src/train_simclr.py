"""Entraînement SimCLR, avec checkpoint régulier et reprise.

Exemple (première expérience, PROTOCOL.md §5 et §8 : color jitter seul, s = 0,5, 100 epochs) :
    python -m src.train_simclr --dataset cifar10 --augment jitter --jitter-s 0.5 --epochs 100 --run-name jitter_s0.5

La durée se donne en pas (--steps) ou en epochs (--epochs, converti en pas : 195 pas/epoch sur CIFAR-10).

Relancer la même commande reprend depuis checkpoints/<run-name>/last.pt s'il existe.
À la reprise, l'ordre des données n'est pas identique bit à bit à un run ininterrompu
(nouveau mélange à partir du pas sauvegardé).

Choix fixés (PROTOCOL.md) : batch 256, bf16 (autocast), Adam lr 3e-4 wd 1e-6 sans schedule, tau 0,5, 32x32.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data import load_dataset
from src.simclr import AUGMENTATIONS, SimCLR, TwoViews, nt_xent

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "flowers102"], required=True)
    duration = p.add_mutually_exclusive_group(required=True)
    duration.add_argument("--steps", type=int, help="nombre total de pas d'optimisation")
    duration.add_argument("--epochs", type=int, help="nombre d'epochs (converti en pas)")
    p.add_argument("--run-name", required=True)
    p.add_argument("--augment", choices=AUGMENTATIONS, required=True,
                   help="jitter : color jitter seul, p = 1 (§5) ; simclr : pipeline SimCLR standard")
    p.add_argument("--jitter-s", type=float, default=0.5)
    p.add_argument("--resolution", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--ckpt-every", type=int, default=100, help="pas entre deux checkpoints")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def save_checkpoint(path: Path, model, opt, step: int, args):
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "args": vars(args),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }, tmp)
    os.replace(tmp, path)  # écriture atomique : pas de checkpoint corrompu si le run est coupé


# Réglages qui doivent être identiques pour reprendre un run (sinon on mélangerait deux expériences)
RESUME_KEYS = ("dataset", "augment", "jitter_s", "resolution", "batch_size", "lr", "weight_decay", "tau", "seed", "steps")


def check_resume_config(config_path: Path, args):
    saved = json.loads(config_path.read_text())
    diff = {k: (saved.get(k), getattr(args, k)) for k in RESUME_KEYS if saved.get(k) != getattr(args, k)}
    if diff:
        lines = "\n".join(f"  {k} : enregistré {old!r}, demandé {new!r}" for k, (old, new) in diff.items())
        raise SystemExit(f"Le run {args.run_name} existe avec d'autres réglages :\n{lines}\n"
                         "Changer --run-name, ou relancer avec les mêmes réglages.")


def main():
    args = parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)

    run_dir = ROOT / "checkpoints" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "last.pt"
    log_path = run_dir / "log.csv"

    dataset = load_dataset(args.dataset, "train",
                           transform=TwoViews(args.resolution, args.jitter_s, augment=args.augment))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.workers, pin_memory=True, persistent_workers=True)
    if args.epochs is not None:
        args.steps = args.epochs * len(loader)

    model = SimCLR().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    step = 0
    if ckpt_path.exists():
        check_resume_config(run_dir / "config.json", args)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        step = ckpt["step"]
        print(f"Reprise depuis {ckpt_path} au pas {step}")
    else:
        (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "step_time_s", "data_wait_s", "max_mem_gb"])

    print(f"{args.dataset} : {len(dataset)} images, {len(loader)} pas/epoch, objectif {args.steps} pas "
          f"(≈ {args.steps / len(loader):.1f} epochs) | augmentation {args.augment}, s = {args.jitter_s}")
    torch.cuda.reset_peak_memory_stats()
    model.train()

    # Temps mesuré par intervalle de log_every pas, entre deux synchronisations GPU
    # (un pas isolé n'a pas de sens : le GPU travaille en asynchrone).
    t_sync, wait_sum, n_int = time.perf_counter(), 0.0, 0
    while step < args.steps:
        t_end = time.perf_counter()
        for (x1, x2), _ in loader:
            wait_sum += time.perf_counter() - t_end  # attente des données (CPU)
            x = torch.cat([x1, x2]).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x)
            z1, z2 = z.chunk(2)
            loss = nt_xent(z1, z2, args.tau)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            n_int += 1

            if step % args.log_every == 0 or step == args.steps:
                torch.cuda.synchronize()
                now = time.perf_counter()
                mem = torch.cuda.max_memory_allocated() / 1e9
                step_time, wait = (now - t_sync) / n_int, wait_sum / n_int
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([step, f"{loss.item():.4f}", f"{step_time:.4f}", f"{wait:.4f}", f"{mem:.2f}"])
                print(f"pas {step:6d}  perte {loss.item():.4f}  {step_time:.3f} s/pas "
                      f"(attente données {wait:.3f})  mém. max {mem:.2f} Go", flush=True)
                t_sync, wait_sum, n_int = now, 0.0, 0

            if step % args.ckpt_every == 0 or step == args.steps:
                save_checkpoint(ckpt_path, model, opt, step, args)
            if step >= args.steps:
                break
            t_end = time.perf_counter()

    print(f"Terminé : {step} pas, checkpoint {ckpt_path}")


if __name__ == "__main__":
    main()
