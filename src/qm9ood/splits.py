"""Train/val/test splits: random, scaffold and size.

Every split returns a dict {"train": idx, "val": idx, "test": idx} of row
indices into data/molecules.parquet, plus a metadata dict. Splits are fixed
once and shared by every model (GBM baseline and all ensemble members), so
model comparisons on a split are paired.

Design choices (also stated in the README):
* Validation: for `random` and `size` it is drawn from the training side,
  so model selection never sees the shifted distribution. For the scaffold
  splits, val is made of whole scaffold groups that are not in train (as in
  DeepChem/Chemprop), so val is itself scaffold-shifted, though less than
  test in the greedy split. Early stopping there sees unseen scaffolds.
* Molecules whose SMILES RDKit cannot sanitise are dropped from every split,
  not just the scaffold split, so all splits cover the same molecules.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def _check_fracs(frac_val: float, frac_test: float) -> None:
    if not (0 < frac_val < 1 and 0 < frac_test < 1 and frac_val + frac_test < 1):
        raise ValueError("fractions must be in (0, 1) and sum to < 1")


def valid_rows(df: pd.DataFrame) -> np.ndarray:
    return df.index[df["smiles_can"].fillna("").str.len() > 0].to_numpy()


# --------------------------------------------------------------------- random
def random_split(df, frac_val=0.1, frac_test=0.1, seed=0):
    _check_fracs(frac_val, frac_test)
    rows = valid_rows(df)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(rows)
    n_test = round(frac_test * len(perm))
    n_val = round(frac_val * len(perm))
    split = dict(
        test=np.sort(perm[:n_test]),
        val=np.sort(perm[n_test : n_test + n_val]),
        train=np.sort(perm[n_test + n_val :]),
    )
    return split, dict(kind="random", seed=seed)


# ------------------------------------------------------------------- scaffold
def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES; "" for acyclic molecules."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES: {smiles}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_split(df, frac_val=0.1, frac_test=0.1, mode="greedy", seed=0,
                   scaffolds: pd.Series | None = None):
    """Group by Murcko scaffold; no scaffold appears in more than one part.

    mode="greedy"   (DeepChem style, deterministic) largest scaffold groups
                    fill train first, then val, and the rarest scaffolds end
                    up in test. Strongest shift; this is the headline split.
    mode="balanced" (Chemprop style) groups larger than half the test size go
                    to train; the rest are shuffled with `seed`. Milder shift.
    """
    _check_fracs(frac_val, frac_test)
    rows = valid_rows(df)
    if scaffolds is None:
        scaffolds = df.loc[rows, "smiles_can"].map(murcko_scaffold)
    groups: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        groups[scaffolds.loc[r]].append(int(r))

    n = len(rows)
    n_train_target = n * (1 - frac_val - frac_test)
    n_val_target = n * frac_val

    if mode == "greedy":
        # size desc, then scaffold string for a deterministic tie-break
        order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    elif mode == "balanced":
        rng = np.random.default_rng(seed)
        big = [kv for kv in groups.items() if len(kv[1]) > n * frac_test / 2]
        small = [kv for kv in groups.items() if len(kv[1]) <= n * frac_test / 2]
        big.sort(key=lambda kv: (-len(kv[1]), kv[0]))
        small.sort(key=lambda kv: kv[0])
        small = [small[i] for i in rng.permutation(len(small))]
        order = big + small
    else:
        raise ValueError(mode)

    train, val, test = [], [], []
    for _, members in order:
        if len(train) + len(members) <= n_train_target:
            train += members
        elif len(val) + len(members) <= n_val_target:
            val += members
        else:
            test += members

    split = {k: np.sort(np.array(v, dtype=int)) for k, v in
             dict(train=train, val=val, test=test).items()}
    meta = dict(
        kind="scaffold", mode=mode, seed=seed if mode == "balanced" else None,
        n_scaffolds=len(groups),
        n_scaffolds_test=len({scaffolds.loc[r] for r in split["test"]}),
        acyclic_in=_where(split, [r for r in rows if scaffolds.loc[r] == ""]),
    )
    return split, meta


def _where(split, members):
    """Which part(s) a group of rows landed in (for metadata)."""
    s = set(members)
    return sorted(k for k, v in split.items() if s & set(v.tolist()))


# ----------------------------------------------------------------------- size
def size_split(df, frac_val=0.1, frac_test=0.1, size_col="n_atoms", seed=0):
    """Train on smaller molecules, test on the largest.

    QM9 is dominated by 9-heavy-atom molecules (most of the dataset), so a
    heavy-atom cut cannot give a ~10% test set. The default therefore uses
    total atom count including H. The cut is the smallest threshold whose
    test set is >= frac_test of the data; ties at the threshold all go to
    test, so the realised fraction is reported in the metadata. Val is a
    random draw from the remaining (smaller) molecules.
    """
    _check_fracs(frac_val, frac_test)
    rows = valid_rows(df)
    size = df.loc[rows, size_col].to_numpy()
    n = len(rows)
    # candidate thresholds from largest down; stop when test >= frac_test
    thr = None
    for t in np.sort(np.unique(size))[::-1]:
        if (size >= t).sum() >= frac_test * n:
            thr = t
            break
    test = rows[size >= thr]
    rest = rows[size < thr]
    rng = np.random.default_rng(seed)
    rest = rng.permutation(rest)
    n_val = round(frac_val * n)
    split = dict(train=np.sort(rest[n_val:]), val=np.sort(rest[:n_val]),
                 test=np.sort(test))
    meta = dict(kind="size", size_col=size_col, threshold=int(thr), seed=seed,
                realised_test_frac=len(test) / n)
    return split, meta


# --------------------------------------------------------------------- checks
def check_split(split, df=None) -> dict:
    """Disjointness checks plus a per-part size summary."""
    parts = list(split)
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            inter = np.intersect1d(split[a], split[b])
            assert len(inter) == 0, f"{a}/{b} overlap: {len(inter)} rows"
    out = {k: int(len(v)) for k, v in split.items()}
    if df is not None:
        # duplicated molecules (same canonical SMILES, different conformer
        # entry) across train/test would be leakage; report, don't fail
        can = df["smiles_can"]
        tr = set(can.iloc[split["train"]])
        out["test_smiles_seen_in_train"] = int(
            sum(s in tr for s in can.iloc[split["test"]]))
    return out
