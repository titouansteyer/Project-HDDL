#!/usr/bin/env bash
# Première expérience (PROTOCOL.md §5, §8, §10) : SimCLR avec color jitter seul, une valeur de s par run.
# Pour chaque s : entraînement SimCLR (100 epochs, ≈ 48 min) puis linear probe (≈ 17 s).
#
# Usage, depuis la racine du projet :
#   bash scripts/run_jitter.sh                  # les 4 valeurs : 0.25 0.5 1.0 1.5
#   bash scripts/run_jitter.sh 0.5 1.0          # seulement certaines valeurs
#
# Pour que ça continue même si on ferme le terminal ou VS Code :
#   nohup bash scripts/run_jitter.sh > checkpoints/run_jitter.log 2>&1 &
#   tail -f checkpoints/run_jitter.log          # suivre l'avancement
#
# Si c'est interrompu, relancer la même commande : chaque run reprend à son dernier checkpoint,
# et un run déjà terminé n'est pas refait (seul son linear probe est recalculé, ≈ 17 s).

set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."

S_VALUES=("${@:-0.25 0.5 1.0 1.5}")
S_VALUES=(${S_VALUES[*]})
EPOCHS=100

# Référence plancher : linear probe sur un ResNet-18 à poids aléatoires (une seule fois)
if [ ! -f checkpoints/random_init_seed0/probe.json ]; then
  python -m src.linear_probe --random-init
fi

for s in "${S_VALUES[@]}"; do
  run="jitter_s$s"
  echo "===== $(date '+%F %T')  run $run : entraînement SimCLR ($EPOCHS epochs)"
  python -m src.train_simclr --dataset cifar10 --augment jitter --jitter-s "$s" --epochs "$EPOCHS" --run-name "$run"
  echo "===== $(date '+%F %T')  run $run : linear probe"
  python -m src.linear_probe --run-name "$run"
done

echo "===== $(date '+%F %T')  terminé. Résultats :"
for f in checkpoints/random_init_seed0/probe.json checkpoints/jitter_s*/probe.json; do
  python -c "import json,sys; r=json.load(open(sys.argv[1])); print(f\"{sys.argv[1]:45s} test {r['test_acc']:.4f}\")" "$f"
done
