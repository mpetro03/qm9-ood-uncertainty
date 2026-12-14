#!/bin/bash
# 3D GNN deep ensemble: 4 splits x 5 seeds = 20 tasks per target, one A100 each.
# NOT RUNNABLE YET: scripts/05_train_gnn.py is a placeholder.
#   MODEL=schnet TARGET=gap sbatch jobs/03_gnn_ensemble.sh
# Check the GPU partition and gres names on the cluster (`sinfo -o "%P %G"`).
#SBATCH --job-name=qm9-gnn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mikhail.petrov@tufts.edu
source jobs/_common.sh

SPLITS=(random scaffold_balanced scaffold size)
i=$SLURM_ARRAY_TASK_ID
SEED=$(( i % 5 ))
SPLIT=${SPLITS[$(( i / 5 ))]}
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/05_train_gnn.py --model "${MODEL:-schnet}" --split "$SPLIT" \
    --target "${TARGET:-gap}" --seed "$SEED" \
    --root "$DATA_DIR/qm9_pyg" --splits "$DATA_DIR/splits" --out results/preds
