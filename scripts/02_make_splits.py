"""Build the fixed splits and save them as data/splits/<name>.npz (+ .json).

    python scripts/02_make_splits.py --table data/molecules.parquet --out data/splits

Splits written
--------------
random            80/10/10, seed 0                     (in-distribution reference)
scaffold          Murcko, greedy (rarest scaffolds in test)   (headline OOD split)
scaffold_balanced Murcko, Chemprop-style, seed 0       (milder scaffold shift)
size              train on smaller molecules, test on the largest ~10% by atom count

All splits use the same molecules and roughly the same train size, so a
difference in error between splits is not a training-set-size effect.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qm9ood.data import read_table  # noqa: E402
from qm9ood.splits import (check_split, murcko_scaffold, random_split,  # noqa: E402
                           scaffold_split, size_split, valid_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/molecules.parquet")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--frac-val", type=float, default=0.1)
    ap.add_argument("--frac-test", type=float, default=0.1)
    a = ap.parse_args()

    df = read_table(a.table)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = valid_rows(df)
    scaf = df.loc[rows, "smiles_can"].map(murcko_scaffold)
    df.loc[rows, ["row"]].assign(scaffold=scaf.values).to_parquet(
        out / "scaffolds.parquet", index=False)

    kw = dict(frac_val=a.frac_val, frac_test=a.frac_test)
    splits = {
        "random": random_split(df, seed=0, **kw),
        "scaffold": scaffold_split(df, mode="greedy", scaffolds=scaf, **kw),
        "scaffold_balanced": scaffold_split(df, mode="balanced", seed=0,
                                            scaffolds=scaf, **kw),
        "size": size_split(df, size_col="n_atoms", seed=0, **kw),
    }

    report = {}
    for name, (split, meta) in splits.items():
        sizes = check_split(split, df)
        np.savez(out / f"{name}.npz", **split)
        # target shift: how different is the test distribution?
        shift = {t: dict(train_mean=float(df.loc[split["train"], t].mean()),
                         test_mean=float(df.loc[split["test"], t].mean()))
                 for t in ("homo", "lumo", "gap")}
        rec = dict(meta=meta, sizes=sizes, target_shift=shift,
                   test_size_mean=float(df.loc[split["test"], "n_atoms"].mean()),
                   train_size_mean=float(df.loc[split["train"], "n_atoms"].mean()))
        (out / f"{name}.json").write_text(json.dumps(rec, indent=2, default=str))
        report[name] = rec
        print(f"{name:18s} {sizes}  {meta}")

    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
