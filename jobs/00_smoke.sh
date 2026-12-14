#!/bin/bash
# Smoke test: unit tests + features for 500 molecules + one tiny GBM fit.
#   sbatch jobs/00_smoke.sh        (run from the repo root)
#SBATCH --job-name=qm9-smoke
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mikhail.petrov@tufts.edu
source jobs/_common.sh

python -m pytest -q tests
python scripts/03_featurize.py --limit 500 --n-jobs 4 --out "$TMPDIR/feat_smoke.npz"
python - <<'PY'
import numpy as np, os
f = np.load(os.environ["TMPDIR"] + "/feat_smoke.npz")
print("smoke features:", f["fp"].shape, f["desc"].shape)
PY
