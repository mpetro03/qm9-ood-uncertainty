# Molecular GNNs out of distribution: QM9 orbital energies under scaffold and size shift

How well do molecular GNNs predict DFT electronic-structure properties for molecules unlike their training data, and does ensemble uncertainty flag the failures?

## Summary

On the QM9 HOMO–LUMO gap (B3LYP/6-31G(2df,p), ~129k molecules), a 5-member SchNet deep ensemble was compared with RDKit fingerprints + descriptors and LightGBM under random, Murcko-scaffold and molecular-size splits with matched training sizes.

* **Accuracy.** The ensemble reaches **43 meV** in distribution, 3.3× better than the 2D baseline (141 meV). It is **robust to size extrapolation** (48 meV on the largest 11% of molecules) where boosted trees fail (403 meV). It is **not robust to new ring systems**: error rises almost 4× on unseen rare scaffolds (163 meV).
* **Uncertainty.** Ensemble σ still **ranks errors** under shift (AUROC ≈ 0.75 for flagging the worst 10%, unchanged from in distribution) but **underestimates their size**: on unseen scaffolds σ grows 1.8× while error grows 3.8×.
* **Calibration.** A variance scale fitted on in-distribution validation data gives 92% coverage of nominal 90% intervals in distribution and on larger molecules, but **74% on unseen scaffolds**. Fitting the scale on held-out scaffolds instead restores 91%.

Practical reading: for a model that will be used on new chemotypes, validate and calibrate on held-out scaffolds, not random molecules.

## Method

**Data.** QM9 via PyTorch Geometric (130,831 molecules after PyG's removal of the 3,054 that failed the original geometry check). 1,819 molecules (1.4%) whose SMILES RDKit cannot sanitise are dropped from *every* split, so all splits cover the same 129,012 molecules. Targets in eV.

**Splits** (≈80/10/10, fixed once and shared by all models, so model comparisons on a split are paired; training sizes 102–103k on every split):

| Split | Construction | Test set |
|---|---|---|
| `random` | uniform, seed 0 | in-distribution reference |
| `scaffold_balanced` | Murcko scaffolds, Chemprop-style balanced shuffle | 1,339 held-out scaffold families |
| `scaffold` | Murcko scaffolds, greedy (DeepChem-style): largest groups to train, rarest to test | 11,821 rare scaffolds, mostly singletons |
| `size` | test = molecules with ≥22 atoms incl. H (10.7%) | larger, more saturated molecules |

* Validation: for `random` and `size`, drawn at random from the training side, so model selection never sees the shift. For the scaffold splits, validation is itself made of whole scaffold groups absent from train (as in DeepChem/Chemprop), i.e. mildly scaffold-shifted.
* Size uses total atom count because 83% of QM9 molecules have exactly 9 heavy atoms. With ≤9 heavy atoms, more atoms means more hydrogens, so the size split is also a shift toward saturated molecules with larger gaps (see the control row).

**Models.**
* Control: predict the training-set mean.
* Baseline: Morgan count fingerprint (r = 2, 2048 bits) + 217 RDKit 2D descriptors → LightGBM (L1 loss, early stopping on val), 3 seeds. Sees the 2D graph only.
* SchNet (PyG; 6 interactions, 128 channels, 5 Å cutoff, mean readout) on DFT geometries; target standardised with train statistics; L1 loss; Adam 5e-4 with plateau decay; early stopping on val; ≤150 epochs. **No hyperparameter tuning**; identical settings and budget on every split. Five seeds form the deep ensemble (prediction = member mean, σ = member standard deviation).

**Evaluation.** MAE with 95% percentile bootstrap CIs over test molecules (2,000 resamples for accuracy, 1,000 for uncertainty metrics). For the ensemble: Spearman ρ between |error| and σ; AUROC of σ for flagging the worst 10% of errors; coverage of central 90% Gaussian intervals, raw and after multiplying σ by one factor fitted (Gaussian NLL) either on the **random split's validation set** (in-distribution calibration, applied to every split) or on **each split's own validation set**.

## Results 1: accuracy under shift (HOMO–LUMO gap)

MAE in meV [95% CI]; "single SchNet" is the mean over the 5 members.

| Split | Control: train mean | Baseline: GBM (fp+desc) | Single SchNet | **SchNet ensemble (this project)** |
|---|---|---|---|---|
| random | 1077 [1064, 1088] | 141 [138, 144] | 54 [53, 55] | **43 [42, 44]** |
| scaffold_balanced | 1078 [1067, 1090] | 183 [180, 186] | 82 [81, 83] | **71 [70, 72]** |
| scaffold | 1132 [1120, 1146] | 294 [289, 300] | 173 [170, 177] | **163 [159, 167]** |
| size | 1600 [1586, 1613] | 403 [397, 409] | 59 [58, 60] | **48 [47, 49]** |

* Ensembling lowers error by ~10 meV on every split.
* Rare scaffolds are the hard shift for both model families; SchNet's lead over the baseline shrinks from 3.3× to 1.8×.
* The size split barely affects SchNet (+5 meV over random for single models) but nearly triples the baseline's error. The control's +523 meV shows the large molecules have systematically different gaps; a likely explanation is that tree ensembles cannot predict outside the range of training targets while a neural network can. *(Hypothesis; not yet tested; see Roadmap.)*

Baseline-only results for HOMO and LUMO (SchNet not yet run on these targets):

| Split | HOMO: control | HOMO: GBM | LUMO: control | LUMO: GBM |
|---|---|---|---|---|
| random | 439 [432, 446] | 99 [97, 101] | 1051 [1039, 1064] | 111 [109, 114] |
| scaffold_balanced | 376 [370, 381] | 131 [129, 133] | 1047 [1035, 1059] | 137 [135, 139] |
| scaffold | 433 [426, 439] | 189 [186, 193] | 1096 [1084, 1110] | 246 [241, 251] |
| size | 344 [339, 349] | 136 [134, 138] | 1537 [1527, 1547] | 239 [235, 244] |

## Results 2: does ensemble uncertainty flag the failures? (HOMO–LUMO gap)

| Split | Ensemble MAE, meV | Mean σ, meV | Spearman ρ(\|err\|, σ) | AUROC, worst 10% | 90% coverage, raw | **90% coverage, calibrated in distribution** | 90% coverage, calibrated on own val |
|---|---|---|---|---|---|---|---|
| random | 43 [42, 44] | 40 [40, 40] | 0.37 [0.35, 0.38] | 0.75 [0.74, 0.77] | 0.78 [0.77, 0.79] | **0.92 [0.92, 0.93]** | 0.92 [0.92, 0.93] |
| scaffold_balanced | 71 [70, 72] | 53 [53, 54] | 0.23 [0.21, 0.24] | 0.69 [0.67, 0.71] | 0.67 [0.66, 0.68] | **0.87 [0.86, 0.87]** | 0.93 [0.92, 0.93] |
| scaffold | 163 [159, 167] | 73 [73, 74] | 0.32 [0.31, 0.34] | 0.75 [0.74, 0.77] | 0.52 [0.51, 0.53] | **0.74 [0.73, 0.75]** | 0.91 [0.91, 0.92] |
| size | 48 [47, 49] | 44 [43, 44] | 0.35 [0.34, 0.37] | 0.75 [0.73, 0.76] | 0.77 [0.76, 0.77] | **0.93 [0.92, 0.93]** | 0.92 [0.91, 0.92] |

Scale factors: in-distribution ×1.79 (fitted on random-split val, applied to all); own val: random ×1.79, scaffold_balanced ×2.26, scaffold ×3.27, size ×1.71.

[![Retention and calibration curves](figures/uncertainty_schnet_gap.png)](figures/uncertainty_schnet_gap.png)

*Left: MAE of the most-confident fraction of test molecules (solid: ranked by σ; dotted: oracle ranking by true error). Right: observed vs expected coverage after in-distribution scaling.*

* The raw ensemble is overconfident even in distribution (78% coverage at nominal 90%), as is common for deep ensembles.
* Under scaffold shift σ increases, but by less than half as much as the error, so intervals calibrated on ordinary data under-cover (74%).
* Ranking quality does not degrade: σ is as useful for deciding *which* molecules to distrust out of distribution as in distribution.
* Calibrating on scaffold-shifted validation data recovers nominal coverage on unseen scaffolds (91%), at the cost of wider intervals in distribution.

## Caveats

* **One split per scheme.** Results reflect one random, one balanced and one greedy scaffold partition; split-to-split variation is not measured.
* **CIs are too narrow.** Bootstraps resample molecules independently, but molecules sharing a scaffold have correlated errors. A scaffold-level (cluster) bootstrap would widen the intervals; the main effects are tens to hundreds of meV and should survive.
* **Scaffold validation sets are shifted** (see Method), so early stopping and "own-val" calibration on those splits used unseen scaffolds. The in-distribution calibration column is the clean test.
* **No tuning, fixed budget.** SchNet uses standard settings and ≤150 epochs; published QM9 numbers come from much longer training. Conclusions are about relative behaviour across splits.
* **2D vs 3D inputs.** The baseline sees only the 2D graph; SchNet sees DFT-optimised geometry, which for a new molecule would itself need a DFT calculation. This favours SchNet.
* **Scope.** QM9 is small, neutral C/H/N/O/F molecules with ≤9 heavy atoms; B3LYP orbital energies are not experimental ionisation potentials or electron affinities. 1,819 RDKit-unparseable molecules are excluded. SchNet results are for the gap only.

## Related work

Uncertainty quantification for molecular property prediction, including ensembles and QM9, has been benchmarked before, e.g. Hirschfeld et al., *J. Chem. Inf. Model.* (2020), [doi:10.1021/acs.jcim.0c00502](https://doi.org/10.1021/acs.jcim.0c00502), and Busk et al., *Mach. Learn.: Sci. Technol.* (2021), [doi:10.1088/2632-2153/ac3eb3](https://doi.org/10.1088/2632-2153/ac3eb3). This project's contribution is a controlled comparison of the same molecules under three kinds of shift, with a 2D baseline, a label-shift control and an explicit in-distribution vs shifted calibration test.

## Roadmap

1. ✅ Splits, RDKit baseline, metrics, Slurm jobs, tests
2. ✅ Baselines for HOMO, LUMO, gap
3. ✅ SchNet 5-member ensemble (gap); uncertainty and calibration analysis
4. Test the extrapolation hypothesis: baseline error on size-test molecules whose gap lies outside the training range
5. Scaffold-level bootstrap CIs
6. Equivariant model: PaiNN (hand-written) on the same splits
7. SchNet/PaiNN for HOMO and LUMO; mean–variance (NLL) ensemble members
8. Optional: PySCF recomputation of the worst-predicted molecules

## Reproduce

See [`env/SETUP.md`](env/SETUP.md). From the repo root on a Slurm cluster:

```bash
cp config.example.sh config.sh && mkdir -p logs      # edit paths
python scripts/01_prepare_qm9.py                       # on a login node if compute nodes are offline
sbatch jobs/01_prepare.sh                              # table -> splits -> RDKit features (CPU)
sbatch jobs/02_baselines.sh                            # 36 LightGBM tasks (CPU)
MODEL=schnet TARGET=gap sbatch jobs/03_gnn_ensemble.sh # 20 tasks: 4 splits x 5 seeds (A100)
python scripts/06_summarize.py                         # results/summary.{md,csv}
python scripts/07_uncertainty.py --model schnet --target gap   # results/uncertainty_*, figures/
```

## Repository layout

```
src/qm9ood/        data.py (QM9 -> table), splits.py, features.py (RDKit), metrics.py
scripts/           01 prepare · 02 splits · 03 features · 04 GBM · 05 GNN · 06 summary · 07 uncertainty
jobs/              Slurm scripts (_common.sh sources config.sh and activates the env)
tests/             fast tests on a hand-made table (no download, no GPU)
env/               environment.yml, SETUP.md
results/, figures/ summary tables and figures (predictions and checkpoints are git-ignored)
```

## Acknowledgements and licences

QM9: Ramakrishnan et al., *Sci. Data* (2014), [doi:10.1038/sdata.2014.22](https://doi.org/10.1038/sdata.2014.22). SchNet: Schütt et al., NeurIPS 2017 ([arXiv:1706.08566](https://arxiv.org/abs/1706.08566)). Deep ensembles: Lakshminarayanan et al., NeurIPS 2017 ([arXiv:1612.01474](https://arxiv.org/abs/1612.01474)). Murcko scaffolds: Bemis & Murcko, *J. Med. Chem.* (1996), [doi:10.1021/jm9602928](https://doi.org/10.1021/jm9602928). PyTorch Geometric (MIT), RDKit (BSD-3), LightGBM (MIT). Code in this repository: MIT.
