"""RDKit features for the gradient-boosting baseline.

Two blocks, stored separately so ablations are cheap:
* Morgan count fingerprint, radius 2, 2048 bits (uint8, counts clipped at 255)
* All RDKit 2D descriptors (Descriptors.CalcMolDescriptors), float32,
  non-finite values set to NaN (LightGBM handles NaN natively)

Both are computed from the sanitised SMILES, i.e. from the 2D graph only.
The GNNs get the DFT geometry; the baseline does not. That asymmetry is part
of the comparison and is stated in the README.
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

FP_RADIUS = 2
FP_BITS = 2048


def _descriptor_names() -> list[str]:
    from rdkit.Chem import Descriptors

    return [n for n, _ in Descriptors.descList]


def _featurize_one(smiles: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    names = _descriptor_names()
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return (np.zeros(FP_BITS, np.uint8),
                np.full(len(names), np.nan, np.float32))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS,
                                                    fpSize=FP_BITS)
    fp = np.minimum(gen.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
    d = Descriptors.CalcMolDescriptors(mol)
    desc = np.array([d.get(n, np.nan) for n in names], dtype=np.float64)
    desc[~np.isfinite(desc)] = np.nan
    desc = np.clip(desc, -1e30, 1e30).astype(np.float32)
    return fp, desc


def featurize(smiles_list, n_jobs: int = 1, chunksize: int = 256):
    """Return (fp uint8 [N, 2048], desc float32 [N, D], descriptor names)."""
    if n_jobs > 1:
        with Pool(n_jobs) as pool:
            out = pool.map(_featurize_one, smiles_list, chunksize=chunksize)
    else:
        out = [_featurize_one(s) for s in smiles_list]
    fp = np.stack([o[0] for o in out])
    desc = np.stack([o[1] for o in out])
    return fp, desc, _descriptor_names()
