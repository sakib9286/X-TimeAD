#!/bin/bash
# Reproduces all runs on one GPU. Usage: bash run_experiments.sh <ServerMachineDataset_dir> <out_dir>
set -e
DATA=$1; OUT=$2; cd "$(dirname "$0")/experiment_code"
ALL=$(ls "$DATA/train" | sed 's/\.txt$//' | sort -V | paste -sd, -)
python preflight.py "$DATA" gpu
for s in 42 43 44; do
  python xtimead.py     --part main --machines "$ALL" --data "$DATA" --out "$OUT/main_seed$s" --seed $s
  python at_baseline.py             --machines "$ALL" --data "$DATA" --out "$OUT/at_seed$s"   --seed $s
done
python xtimead.py --part sens --machines machine-1-1,machine-2-1,machine-3-2 --data "$DATA" --out "$OUT/sens_seed42" --seed 42
python xtimead.py --part mask --machines "$ALL" --data "$DATA" --out "$OUT/mask_seed42" --seed 42
