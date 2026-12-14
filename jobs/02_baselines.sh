#!/bin/bash
# RDKit + LightGBM baseline: 4 splits x 3 targets x 3 seeds = 36 tasks.
#   sbatch jobs/02_baselines.sh
#   FEATURES=fp sbatch jobs/02_baselines.sh      # ablation: fingerprint only
#SBATCH --job-name=qm9-gbm
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-35
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mikhail.petrov@tufts.edu
source jobs/_common.sh

SPLITS=(random scaffold_balanced scaffold size)
TARGETS=(homo lumo gap)
N_SEEDS=3
i=$SLURM_ARRAY_TASK_ID
SEED=$(( i % N_SEEDS ))
TARGET=${TARGETS[$(( (i / N_SEEDS) % 3 ))]}
SPLIT=${SPLITS[$(( i / (N_SEEDS * 3) ))]}

python scripts/04_train_gbm.py --split "$SPLIT" --target "$TARGET" --seed "$SEED" \
    --features "${FEATURES:-fp+desc}" \
    --table "$DATA_DIR/molecules.parquet" --feat "$DATA_DIR/features.npz" \
    --splits "$DATA_DIR/splits" --out results/preds --n-jobs "$SLURM_CPUS_PER_TASK"
