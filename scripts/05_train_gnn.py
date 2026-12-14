"""(Next step — not implemented yet.) Train one ensemble member of a 3D GNN.

    python scripts/05_train_gnn.py --model painn --split scaffold --target gap --seed 0

Contract, so jobs/03_gnn_ensemble.sh and scripts/06_summarize.py already work:
* inputs: data/qm9_pyg (PyG QM9, same row order as data/molecules.parquet),
  data/splits/<split>.npz
* one member per seed (0-4); members differ only in init and data order
* early stopping / checkpoint selection on the split's val set (train side)
* target standardised with train-set mean/std
* output: results/preds/<model>__<split>__<target>__seed<k>.parquet with
  columns row, part, y_true, y_pred, y_std; y_std = NaN for single members.
  The ensemble mean/std is formed at analysis time from the 5 member files.

Plan: PyG's SchNet first (invariant, simplest, published QM9 numbers), then an
equivariant model. PyG 2.8 ships SchNet, DimeNet++ and ViSNet but not PaiNN:
either use ViSNet (equivariant, in PyG) or write PaiNN (~150 lines, Schütt et
al. 2021) on top of PyG's radius_graph. Writing PaiNN shows more, costs ~1 day.
"""
import sys

if __name__ == "__main__":
    sys.exit("05_train_gnn.py is a placeholder; see its docstring.")
