"""Summarise test predictions into results/summary.md and results/summary.csv.

    python scripts/06_summarize.py

For each (model, split, target):
* test MAE averaged over seeds, 95% bootstrap CI over molecules (seeds kept
  paired inside each resample)
* OOD penalty: MAE(split) - MAE(random), independent bootstraps
* Control: "train mean" (predict the training-set mean of the target)
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qm9ood.data import read_table  # noqa: E402
from qm9ood.metrics import bootstrap_ci, unpaired_diff_ci  # noqa: E402

TAG = re.compile(r"(?P<model>.+)__(?P<split>.+)__(?P<target>homo|lumo|gap)__seed(?P<seed>\d+)")
SPLIT_ORDER = ["random", "scaffold_balanced", "scaffold", "size"]


def seed_mean_mae(y, P):
    """MAE averaged over seeds; P is [n_molecules, n_seeds]."""
    return float(np.mean(np.abs(P - y[:, None])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--table", default="data/molecules.parquet")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="results/summary")
    a = ap.parse_args()

    groups = defaultdict(list)
    for f in sorted(Path(a.preds).glob("*.parquet")):
        m = TAG.fullmatch(f.stem)
        if m:
            groups[(m["model"], m["split"], m["target"])].append(f)

    # assemble y [n] and P [n, seeds] per group, test part only
    data = {}
    for key, files in groups.items():
        dfs = [pd.read_parquet(f).query("part == 'test'").sort_values("row")
               for f in files]
        rows = dfs[0]["row"].to_numpy()
        assert all((d["row"].to_numpy() == rows).all() for d in dfs)
        data[key] = (dfs[0]["y_true"].to_numpy(),
                     np.stack([d["y_pred"].to_numpy() for d in dfs], 1))

    # train-mean control for every (split, target) we have predictions for
    table = read_table(a.table)
    for split, target in {(k[1], k[2]) for k in data}:
        sp = np.load(Path(a.splits) / f"{split}.npz")
        y = table[target].to_numpy()
        yt = y[np.sort(sp["test"])]
        data[("control: train mean", split, target)] = (
            yt, np.full((len(yt), 1), y[sp["train"]].mean()))

    recs = []
    for (model, split, target), (y, P) in data.items():
        pt, lo, hi = bootstrap_ci(y, P, seed_mean_mae)
        rec = dict(model=model, split=split, target=target, n_test=len(y),
                   n_seeds=P.shape[1], mae=pt, mae_lo=lo, mae_hi=hi)
        ref = data.get((model, "random", target))
        if ref is not None and split != "random":
            d, dlo, dhi = unpaired_diff_ci(y, P, ref[0], ref[1], seed_mean_mae)
            rec.update(ood_penalty=d, ood_lo=dlo, ood_hi=dhi)
        recs.append(rec)

    res = pd.DataFrame(recs)
    res["split"] = pd.Categorical(res["split"], SPLIT_ORDER, ordered=True)
    res = res.sort_values(["target", "split", "model"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(f"{a.out}.csv", index=False)

    lines = ["MAE in meV, mean over seeds, 95% bootstrap CI over test molecules.",
             "OOD penalty = MAE(split) − MAE(random), same model.", ""]
    for target, g in res.groupby("target", sort=False):
        lines += [f"### {target.upper()}", "",
                  "| Split | Model | n test | MAE [95% CI] | OOD penalty [95% CI] |",
                  "|---|---|---:|---|---|"]
        for _, r in g.iterrows():
            pen = ("—" if pd.isna(r.get("ood_penalty")) else
                   f"{1e3*r.ood_penalty:+.0f} [{1e3*r.ood_lo:+.0f}, {1e3*r.ood_hi:+.0f}]")
            lines.append(f"| {r.split} | {r.model} | {r.n_test} | "
                         f"{1e3*r.mae:.0f} [{1e3*r.mae_lo:.0f}, {1e3*r.mae_hi:.0f}] | {pen} |")
        lines.append("")
    Path(f"{a.out}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
