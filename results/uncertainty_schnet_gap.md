## schnet deep ensemble, GAP (test sets, 95% bootstrap CI)

| Split | K | Ensemble MAE, meV | Member MAE, meV | Mean σ, meV | Spearman ρ(|err|, σ) | AUROC worst 10% | 90% coverage, raw | 90% coverage, calibrated on random-split val | 90% coverage, calibrated on own val |
|---|---:|---|---|---|---|---|---|---|---|
| random | 5 | 43 [42, 44] | 54 [53, 55] | 40 [40, 40] | 0.37 [0.35, 0.38] | 0.75 [0.74, 0.77] | 0.78 [0.77, 0.79] | 0.92 [0.92, 0.93] | 0.92 [0.92, 0.93] |
| scaffold_balanced | 5 | 71 [70, 72] | 82 [81, 83] | 53 [53, 54] | 0.23 [0.21, 0.24] | 0.69 [0.67, 0.71] | 0.67 [0.66, 0.68] | 0.87 [0.86, 0.87] | 0.93 [0.92, 0.93] |
| scaffold | 5 | 163 [159, 167] | 173 [170, 177] | 73 [73, 74] | 0.32 [0.31, 0.34] | 0.75 [0.74, 0.77] | 0.52 [0.51, 0.53] | 0.74 [0.73, 0.75] | 0.91 [0.91, 0.92] |
| size | 5 | 48 [47, 49] | 59 [58, 60] | 44 [43, 44] | 0.35 [0.34, 0.37] | 0.75 [0.73, 0.76] | 0.77 [0.76, 0.77] | 0.93 [0.92, 0.93] | 0.92 [0.91, 0.92] |

Calibrated on random-split val: σ × 1.79 on every split (in-distribution calibration). Own val: one factor fitted on each split's val set; for the scaffold splits that val set is itself scaffold-shifted, so this is not in-distribution calibration there: random ×1.79, scaffold_balanced ×2.26, scaffold ×3.27, size ×1.71.
