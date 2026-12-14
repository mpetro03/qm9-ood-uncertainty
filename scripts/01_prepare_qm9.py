"""Download QM9 via PyG (first run only) and write data/molecules.parquet.

    python scripts/01_prepare_qm9.py --root data/qm9_pyg --out data/molecules.parquet

Needs internet on first run (deepchem S3 + figshare). On clusters where compute
nodes are offline, run this once on a login/transfer node.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qm9ood.data import build_molecule_table, load_pyg_qm9  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/qm9_pyg")
    ap.add_argument("--out", default="data/molecules.parquet")
    a = ap.parse_args()

    ds = load_pyg_qm9(a.root)
    df = build_molecule_table(ds)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)

    summary = dict(
        n_molecules=len(df),
        n_unsanitisable=int((df["smiles_can"] == "").sum()),
        n_unique_canonical=int(df.loc[df["smiles_can"] != "", "smiles_can"].nunique()),
        n_heavy_counts=df["n_heavy"].value_counts().sort_index().to_dict(),
        n_atoms_quantiles=df["n_atoms"].quantile([0, .5, .8, .9, 1]).to_dict(),
        targets_eV={t: dict(mean=float(df[t].mean()), std=float(df[t].std()))
                    for t in ("homo", "lumo", "gap")},
    )
    Path(a.out).with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, default=int))
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
