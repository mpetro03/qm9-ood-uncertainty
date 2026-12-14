"""Load QM9 from PyTorch Geometric and write a flat molecule table.

The table (data/molecules.parquet) is the single source of truth that every
split, baseline and GNN run indexes into. Its row order is PyG's dataset order,
so `row` can be used directly as an index into `torch_geometric.datasets.QM9`.

Columns
-------
row       position in the PyG dataset (0 .. N-1)
name      GDB-9 identifier, e.g. "gdb_1234" (stable across PyG versions)
smiles    SMILES written by PyG from the SDF (unsanitised mol, explicit H)
smiles_can  canonical heavy-atom SMILES after RDKit sanitisation ("" if it fails)
n_atoms   atoms including hydrogens
n_heavy   heavy atoms
homo, lumo, gap   targets in eV (B3LYP/6-31G(2df,p), as in QM9)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import TARGETS


def canonical_smiles(smi: str) -> str:
    """Sanitised, H-suppressed canonical SMILES, or "" if RDKit rejects it."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def load_pyg_qm9(root: str | Path):
    """Return the PyG QM9 dataset, refusing the SMILES-less fallback.

    PyG only parses the raw SDF (and stores SMILES) when RDKit is importable at
    *first* processing. Otherwise it downloads a pre-processed copy without
    SMILES, which would silently break the scaffold split.
    """
    try:
        import rdkit  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("Install rdkit before the first QM9 download.") from e
    from torch_geometric.datasets import QM9

    ds = QM9(str(root))
    if not hasattr(ds[0], "smiles"):
        raise RuntimeError(
            f"{root} holds the pre-processed QM9 without SMILES. Delete "
            f"{root}/processed and {root}/raw and re-run with rdkit installed."
        )
    return ds


def build_molecule_table(ds) -> pd.DataFrame:
    """Flatten a PyG QM9 dataset into one row per molecule."""
    y = ds._data.y.numpy() if hasattr(ds, "_data") else ds.data.y.numpy()
    rows = []
    for i in range(len(ds)):
        d = ds[i]
        z = d.z.numpy()
        rows.append(
            dict(
                row=i,
                name=d.name,
                smiles=d.smiles,
                n_atoms=int(len(z)),
                n_heavy=int((z > 1).sum()),
            )
        )
    df = pd.DataFrame(rows)
    for t, col in TARGETS.items():
        df[t] = y[:, col].astype(np.float64)
    df["smiles_can"] = [canonical_smiles(s) for s in df["smiles"]]
    return df


def read_table(path: str | Path = "data/molecules.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)
    assert (df["row"].values == np.arange(len(df))).all(), "row order broken"
    return df
