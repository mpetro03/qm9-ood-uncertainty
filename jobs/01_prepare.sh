#!/bin/bash
# QM9 table -> splits -> RDKit features. CPU only, ~20-30 min.
# The QM9 download needs internet: if compute nodes are offline, run
#   python scripts/01_prepare_qm9.py
# once on a login node first; this job then reuses the processed copy.
#   sbatch jobs/01_prepare.sh
#SBATCH --job-name=qm9-prepare
#SBATCH --partition=batch
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mikhail.petrov@tufts.edu
source jobs/_common.sh

python scripts/01_prepare_qm9.py --root "$DATA_DIR/qm9_pyg" --out "$DATA_DIR/molecules.parquet"
python scripts/02_make_splits.py --table "$DATA_DIR/molecules.parquet" --out "$DATA_DIR/splits"
python scripts/03_featurize.py --table "$DATA_DIR/molecules.parquet" --out "$DATA_DIR/features.npz" \
    --n-jobs "$SLURM_CPUS_PER_TASK"
