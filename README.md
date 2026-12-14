# Molecular GNNs out of distribution: QM9 orbital energies under scaffold and size shift

> **Status: in progress.** Splits, RDKit baseline and evaluation code are done and tested; the 3D GNN ensemble is next. Results tables below are placeholders.

## Summary

How well do molecular GNNs predict DFT electronic-structure properties for molecules unlike their training data, and does ensemble uncertainty flag the failures?

* **Targets:** HOMO, LUMO and HOMO–LUMO gap from QM9 (B3LYP/6-31G(2df,p), ~131k molecules, ≤9 heavy atoms C/N/O/F). Frontier-orbital energies are crude but standard proxies for reactivity.
* **Shifts:** random (reference), Murcko scaffold, and size (train on smaller molecules, test on the largest).
* **Models:** RDKit fingerprints + descriptors with gradient boosting (baseline) vs a 3D GNN deep ensemble (5 members).
* **Questions:** (1) how much error grows under each shift, for each model; (2) whether the ensemble's predicted uncertainty is calibrated out of distribution and ranks its own errors.

## Method

**Data.** QM9 via PyTorch Geometric (the 3,054 molecules that failed the original geometry check are already excluded by PyG). One flat table, `data/molecules.parquet`, indexes everything; molecules whose SMILES RDKit cannot sanitise are dropped from *every* split so all splits cover the same molecules.

**Splits** (80/10/10, fixed once, shared by all models, so model comparisons on a split are paired):

| Split | Construction | What it tests |
|---|---|---|
| `random` | uniform, seed 0 | in-distribution reference |
| `scaffold` | Murcko scaffolds, greedy: largest groups to train, rarest scaffolds to test (DeepChem style) | new ring systems; headline OOD split |
| `scaffold_balanced` | Murcko scaffolds, Chemprop-style balanced shuffle, seed 0 | milder scaffold shift |
| `size` | test = largest ~10% by total atom count (incl. H) | extrapolation in size |

* Validation always comes from the training side of the shift; early stopping and model selection never see the test distribution.
* The size split uses total atoms, not heavy atoms: most QM9 molecules have exactly 9 heavy atoms, so a heavy-atom cut cannot give a ~10% test set.
* All splits have about the same training size, so a difference between splits is not a training-set-size effect.

**Models.**
* Control: predict the training-set mean.
* Baseline: Morgan count fingerprint (r=2, 2048 bits) + all RDKit 2D descriptors → LightGBM (L1 loss, early stopping on val), 3 seeds. 2D graph only.
* This project: 3D GNN on the DFT geometries (SchNet, then an equivariant model), 5-member deep ensemble differing only in initialisation and data order. *(next step)*

**Evaluation.** MAE in meV with 95% percentile bootstrap CIs over test molecules (2,000 resamples). Differences between models on a split use a paired bootstrap; the "OOD penalty" (MAE on a shifted split minus MAE on random) uses independent bootstraps. For the ensemble: Gaussian NLL, coverage of central intervals, miscalibration area, Spearman ρ between |error| and predicted std, and retention curves against oracle and random orderings.

**Optional label check.** Recompute 50–100 test molecules, including the worst GNN errors, with PySCF at the QM9 level of theory to separate model errors from label noise.

## Results

*Pending.* `scripts/06_summarize.py` writes `results/summary.md` in this format:

| Split | Model | n test | MAE, meV [95% CI] | OOD penalty, meV [95% CI] |
|---|---|---:|---|---|
| random | Baseline: GBM (fp+desc) | | | — |
| scaffold | Baseline: GBM (fp+desc) | | | |
| scaffold | Ensemble GNN (this project) | | | |

## Caveats

* QM9 is small, rigid, neutral molecules with ≤9 heavy atoms. "Out of distribution" here is a mild shift compared with drug-like or covalent chemistry; conclusions are about *relative* robustness, not absolute performance on real drug-discovery targets.
* B3LYP orbital energies are not experimental ionisation potentials or electron affinities; the labels have their own systematic error.
* The baseline sees the 2D graph, the GNN sees the DFT-optimised 3D geometry. In practice that geometry would itself need a DFT calculation, so this setting flatters 3D models.
* QM9 has some molecules that share a canonical SMILES (stereoisomers/duplicates); `02_make_splits.py` reports how many test SMILES also appear in train.

## Roadmap

1. ✅ Repo skeleton: splits, RDKit baseline, metrics, Slurm jobs, tests
2. Run baselines on the cluster; fill the table
3. SchNet ensemble (PyG), then an equivariant model (ViSNet from PyG or a hand-written PaiNN)
4. Calibration and error-vs-uncertainty analysis out of distribution
5. Optional: PySCF recomputation of worst errors

## Reproduce

See [`env/SETUP.md`](env/SETUP.md) for the environment and two QM9 download traps.

```bash
cp config.example.sh config.sh && mkdir -p logs
sbatch jobs/00_smoke.sh             # tests + 500-molecule featurisation
python scripts/01_prepare_qm9.py    # on a login node if compute nodes are offline
sbatch jobs/01_prepare.sh           # table -> splits -> features (~30 min, CPU)
sbatch jobs/02_baselines.sh         # 36 tasks: 4 splits x 3 targets x 3 seeds (CPU)
MODEL=schnet TARGET=gap sbatch jobs/03_gnn_ensemble.sh   # 20 tasks, A100 (next step)
python scripts/06_summarize.py      # results/summary.{md,csv}
```

## Repository layout

```
src/qm9ood/        data.py (QM9 -> table), splits.py, features.py (RDKit), metrics.py (bootstrap, calibration)
scripts/           01 prepare · 02 splits · 03 features · 04 GBM baseline · 05 GNN (stub) · 06 summarise
jobs/              Slurm scripts (_common.sh sources config.sh and activates the env)
tests/             fast tests on a hand-made table (no download, no GPU)
env/               environment.yml, SETUP.md
results/, figures/ summary tables and figures (predictions are git-ignored)
```

## Acknowledgements and licences

QM9: Ramakrishnan et al., *Sci. Data* 1, 140022 (2014). PyTorch Geometric (MIT), RDKit (BSD-3), LightGBM (MIT). Code in this repository: MIT.
