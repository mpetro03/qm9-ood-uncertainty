"""Fast tests on a hand-made QM9-like table (no download, no torch)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qm9ood.data import canonical_smiles  # noqa: E402
from qm9ood.features import FP_BITS, featurize  # noqa: E402
from qm9ood.metrics import (bootstrap_ci, coverage, mae,  # noqa: E402
                            paired_diff_ci, retention_curve)
from qm9ood.splits import (check_split, murcko_scaffold, random_split,  # noqa: E402
                           scaffold_split, size_split)

SMILES = [
    "C", "CC", "CCC", "CCO", "CCN", "CC(C)C", "CCCC", "CCOC",       # acyclic
    "C1CC1", "CC1CC1", "OC1CC1", "NC1CC1",                           # cyclopropane
    "c1ccoc1", "Cc1ccoc1", "Oc1ccoc1",                               # furan
    "C1CCCC1", "CC1CCCC1",                                           # cyclopentane
    "c1ccccc1", "Cc1ccccc1",                                         # benzene
    "C1CC2CC12", "O=C1CCC1", "c1cn[nH]c1", "C1COC1", "N#CC1CC1",
    "CC#N", "OCC#C", "C1=CC=CC1", "c1ccncc1", "O=C1NCC1", "CC1(C)CC1",
]


@pytest.fixture
def table():
    from rdkit import Chem

    rows = []
    for i, s in enumerate(SMILES):
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        rows.append(dict(row=i, name=f"gdb_{i}", smiles=s,
                         n_atoms=m.GetNumAtoms(), n_heavy=m.GetNumHeavyAtoms(),
                         gap=float(i) / 10, smiles_can=canonical_smiles(s)))
    return pd.DataFrame(rows)


def _all(split):
    return np.sort(np.concatenate(list(split.values())))


def test_canonical_rejects_garbage():
    assert canonical_smiles("C1CC") == ""
    assert canonical_smiles("[H]C([H])([H])[H]") == "C"


def test_murcko_acyclic_empty():
    assert murcko_scaffold("CCO") == ""
    assert murcko_scaffold("Cc1ccccc1") == "c1ccccc1"


def test_random_split_partition(table):
    sp, _ = random_split(table, seed=1)
    check_split(sp, table)
    assert (_all(sp) == table.index.to_numpy()).all()
    sp2, _ = random_split(table, seed=1)
    assert all((sp[k] == sp2[k]).all() for k in sp)


@pytest.mark.parametrize("mode", ["greedy", "balanced"])
def test_scaffold_no_leakage(table, mode):
    sp, meta = scaffold_split(table, mode=mode, seed=0)
    check_split(sp, table)
    assert (_all(sp) == table.index.to_numpy()).all()
    scaf = table["smiles_can"].map(murcko_scaffold)
    sets = {k: set(scaf.iloc[v]) for k, v in sp.items()}
    assert not (sets["train"] & sets["test"])
    assert not (sets["train"] & sets["val"])
    assert not (sets["val"] & sets["test"])
    # greedy: the biggest group (acyclic, "") must be in train
    if mode == "greedy":
        assert "" in sets["train"] and meta["acyclic_in"] == ["train"]


def test_size_split_largest_in_test(table):
    sp, meta = size_split(table, frac_test=0.2)
    check_split(sp, table)
    n = table["n_atoms"].to_numpy()
    assert n[sp["test"]].min() >= meta["threshold"] > n[sp["train"]].max()
    assert n[sp["val"]].max() < meta["threshold"]
    assert meta["realised_test_frac"] >= 0.2


def test_unsanitisable_dropped(table):
    t = table.copy()
    t.loc[3, "smiles_can"] = ""
    for sp, _ in (random_split(t), scaffold_split(t), size_split(t)):
        assert 3 not in _all(sp)


def test_featurize_shapes():
    fp, desc, names = featurize(["CCO", "c1ccccc1", ""])
    assert fp.shape == (3, FP_BITS) and desc.shape == (3, len(names))
    assert fp[0].sum() > 0 and np.isnan(desc[2]).all()


def test_bootstrap_and_paired():
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    good, bad = y + 0.1 * rng.normal(size=500), y + 0.5 * rng.normal(size=500)
    pt, lo, hi = bootstrap_ci(y, good)
    assert lo < pt < hi and abs(pt - mae(y, good)) < 1e-12
    d, dlo, dhi = paired_diff_ci(y, bad, good)
    assert dlo > 0  # bad is clearly worse


def test_calibration_helpers():
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.1, 1.0, size=20000)
    y = rng.normal(0, sigma)
    cov = coverage(y, np.zeros_like(y), sigma)
    assert abs(cov[0.9] - 0.9) < 0.01
    rc = retention_curve(y, np.zeros_like(y), sigma)
    assert rc[0]["mae"] < rc[-1]["mae"]  # confident subset has lower error
