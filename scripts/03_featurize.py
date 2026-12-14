"""Compute RDKit features once for all molecules -> data/features.npz.

    python scripts/03_featurize.py --table data/molecules.parquet --n-jobs 16
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qm9ood.data import read_table  # noqa: E402
from qm9ood.features import FP_BITS, FP_RADIUS, featurize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/molecules.parquet")
    ap.add_argument("--out", default="data/features.npz")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="smoke test")
    a = ap.parse_args()

    df = read_table(a.table)
    smiles = df["smiles_can"].fillna("").tolist()[: a.limit]
    t0 = time.time()
    fp, desc, names = featurize(smiles, n_jobs=a.n_jobs)
    np.savez_compressed(a.out, fp=fp, desc=desc, desc_names=np.array(names),
                        fp_radius=FP_RADIUS, fp_bits=FP_BITS)
    nan_frac = np.isnan(desc).mean(0)
    print(f"{len(smiles)} molecules in {time.time() - t0:.0f}s; fp {fp.shape}, "
          f"desc {desc.shape}; descriptors with any NaN: {(nan_frac > 0).sum()}")


if __name__ == "__main__":
    main()
