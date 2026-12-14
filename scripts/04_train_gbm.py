"""Gradient-boosting baseline on RDKit features, one (split, target, seed).

    python scripts/04_train_gbm.py --split scaffold --target gap --seed 0

Writes results/preds/gbm-<features>__<split>__<target>__seed<k>.parquet with
columns row, part, y_true, y_pred, y_std (NaN: the GBM gives no uncertainty).
This is the shared prediction schema; the GNN ensemble writes the same one.

Early stopping uses the split's val set, which for OOD splits comes from the
training side of the shift (never the test distribution).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qm9ood.data import read_table  # noqa: E402
from qm9ood.metrics import mae  # noqa: E402

PARAMS = dict(objective="regression_l1",   # MAE is the QM9 convention
              metric="l1", learning_rate=0.05, num_leaves=127,
              min_data_in_leaf=20, feature_fraction=0.5, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1)
MAX_ROUNDS, PATIENCE = 5000, 200


def load_X(path, which):
    f = np.load(path)
    blocks = []
    if which in ("fp", "fp+desc"):
        blocks.append(f["fp"].astype(np.float32))
    if which in ("desc", "fp+desc"):
        blocks.append(f["desc"])
    return np.hstack(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--target", required=True, choices=["homo", "lumo", "gap"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default="fp+desc",
                    choices=["fp", "desc", "fp+desc"])
    ap.add_argument("--table", default="data/molecules.parquet")
    ap.add_argument("--feat", default="data/features.npz")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="results/preds")
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()

    import lightgbm as lgb

    df = read_table(a.table)
    X = load_X(a.feat, a.features)
    y = df[a.target].to_numpy()
    sp = np.load(Path(a.splits) / f"{a.split}.npz")
    tr, va, te = sp["train"], sp["val"], sp["test"]

    t0 = time.time()
    params = dict(PARAMS, seed=a.seed, num_threads=a.n_jobs)
    dtr = lgb.Dataset(X[tr], y[tr], free_raw_data=False)
    dva = lgb.Dataset(X[va], y[va], reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=MAX_ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    elapsed = time.time() - t0

    parts = np.concatenate([np.full(len(va), "val"), np.full(len(te), "test")])
    idx = np.concatenate([va, te])
    pred = model.predict(X[idx], num_iteration=model.best_iteration)
    out = pd.DataFrame(dict(row=idx, part=parts, y_true=y[idx], y_pred=pred,
                            y_std=np.nan))
    tag = f"gbm-{a.features}__{a.split}__{a.target}__seed{a.seed}"
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out.to_parquet(Path(a.out) / f"{tag}.parquet", index=False)

    info = dict(tag=tag, best_iteration=int(model.best_iteration),
                seconds=round(elapsed, 1), max_rounds=MAX_ROUNDS,
                val_mae=mae(y[va], pred[: len(va)]),
                test_mae=mae(y[te], pred[len(va):]), params=PARAMS)
    (Path(a.out) / f"{tag}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "params"}))


if __name__ == "__main__":
    main()
