#!/bin/bash
# 3D GNN deep ensemble: 4 splits x 5 seeds = 20 tasks per target, one A100 each.
#   MODEL=schnet TARGET=gap sbatch jobs/03_gnn_ensemble.sh
#   sbatch --array=0 jobs/03_gnn_ensemble.sh          # one task (random split, seed 0)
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

# Same budget on every split: <=150 epochs, early stop after 25 without
# val improvement, and a 10 h wall-clock cap (under the 12 h Slurm limit).
python scripts/05_train_gnn.py --model "${MODEL:-schnet}" --split "$SPLIT" \
    --target "${TARGET:-gap}" --seed "$SEED" \
    --root "$DATA_DIR/qm9_pyg" --splits "$DATA_DIR/splits" \
    --out results/preds --ckpt-dir results/ckpt \
    --max-epochs 150 --patience 25 --max-hours 10 --num-workers 6
