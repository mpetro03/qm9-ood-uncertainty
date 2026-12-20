"""Deep-ensemble uncertainty under shift -> results/uncertainty.{md,csv} + figure.

    python scripts/07_uncertainty.py --model schnet --target gap

For each split, from the K seed files of one model:
  mu = mean over members, sigma = std over members (ddof=1)

Reported on the TEST part:
* ensemble MAE (and mean single-member MAE, to show what ensembling buys)
* Spearman rho(|error|, sigma)              does sigma rank its own errors?
* AUROC of sigma for flagging the worst 10% of errors
* mean sigma vs MAE                         does sigma grow with the shift?
* coverage of the 90% interval and miscalibration area, both
  (a) raw ensemble sigma and
  (b) sigma * s_split, one scale fitted on that split's own val set
  (c) sigma * s_id, the scale fitted on the RANDOM split's val set, applied
      to every split. (c) is the in-distribution calibration test: does a
      calibration fitted on ordinary data survive the shift?
  Note: for the scaffold splits the val set is itself scaffold-shifted
  (val scaffolds are disjoint from train), so (b) is NOT in-distribution
  there. For random and size, val is drawn from the training side.
95% CIs: percentile bootstrap over test molecules.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qm9ood.metrics import (coverage, gaussian_nll, miscalibration_area,  # noqa: E402
                            retention_curve)

TAG = re.compile(r"(?P<model>.+)__(?P<split>.+)__(?P<target>homo|lumo|gap)__seed(?P<seed>\d+)")
SPLIT_ORDER = ["random", "scaffold_balanced", "scaffold", "size"]


def load_ensemble(files):
    dfs = [pd.read_parquet(f).sort_values(["part", "row"]).reset_index(drop=True)
           for f in files]
    for d in dfs[1:]:
        assert (d[["part", "row"]].values == dfs[0][["part", "row"]].values).all()
    P = np.stack([d["y_pred"].to_numpy() for d in dfs], 1)
    base = dfs[0][["row", "part", "y_true"]].copy()
    base["mu"], base["sigma"] = P.mean(1), P.std(1, ddof=1)
    base["member_abs_err"] = np.abs(P - base["y_true"].to_numpy()[:, None]).mean(1)
    return base


def fit_scale(y, mu, sigma):
    """Single multiplicative factor on sigma minimising Gaussian NLL.

    Closed form: s^2 = mean(z^2), z = (y - mu) / sigma.
    """
    z = (y - mu) / np.maximum(sigma, 1e-8)
    return float(np.sqrt(np.mean(z ** 2)))


def auroc(score, positive):
    """P(score of a positive > score of a negative), ties counted half."""
    r = stats.rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def summarise(t, s_val, s_id, n_boot=1000, seed=0):
    y, mu, sg = t["y_true"].to_numpy(), t["mu"].to_numpy(), t["sigma"].to_numpy()
    err = np.abs(y - mu)

    def stats_of(i):
        e = err[i]
        worst = e >= np.quantile(e, 0.9)
        return dict(
            mae=e.mean(),
            member_mae=t["member_abs_err"].to_numpy()[i].mean(),
            mean_sigma=sg[i].mean(),
            spearman=stats.spearmanr(e, sg[i])[0],
            auroc_worst10=auroc(sg[i], worst),
            cov90_raw=coverage(y[i], mu[i], sg[i], (0.9,))[0.9],
            cov90_cal=coverage(y[i], mu[i], s_val * sg[i], (0.9,))[0.9],
            cov90_idcal=coverage(y[i], mu[i], s_id * sg[i], (0.9,))[0.9],
            miscal_idcal=miscalibration_area(y[i], mu[i], s_id * sg[i]),
            miscal_raw=miscalibration_area(y[i], mu[i], sg[i]),
            miscal_cal=miscalibration_area(y[i], mu[i], s_val * sg[i]),
            nll_cal=gaussian_nll(y[i], mu[i], s_val * sg[i]),
        )

    point = stats_of(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    boots = [stats_of(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
    out = {}
    for k, v in point.items():
        b = np.array([bb[k] for bb in boots])
        out[k], out[k + "_lo"], out[k + "_hi"] = v, *np.quantile(b, [0.025, 0.975])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="schnet")
    ap.add_argument("--target", default="gap")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--out", default="results/uncertainty")
    ap.add_argument("--fig", default="figures/uncertainty")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()

    files = defaultdict(list)
    for f in sorted(Path(a.preds).glob(f"{a.model}__*__{a.target}__seed*.parquet")):
        m = TAG.fullmatch(f.stem)
        if m:
            files[m["split"]].append(f)
    splits = [s for s in SPLIT_ORDER if len(files.get(s, [])) >= 2]
    if not splits:
        sys.exit(f"no split has >= 2 seeds for {a.model}/{a.target} in {a.preds}")

    if "random" not in splits:
        sys.exit("need the random split to fit the in-distribution scale")
    recs, curves, s_id = [], {}, None
    for split in splits:
        e = load_ensemble(files[split])
        v, t = e[e.part == "val"], e[e.part == "test"]
        s_val = fit_scale(v.y_true.to_numpy(), v.mu.to_numpy(), v.sigma.to_numpy())
        if split == "random":
            s_id = s_val
        r = summarise(t, s_val, s_id, n_boot=a.n_boot)
        r.update(split=split, n_members=len(files[split]), n_test=len(t),
                 val_scale=s_val)
        recs.append(r)
        curves[split] = (t, s_val)
        print(f"{split:18s} K={len(files[split])}  MAE {1e3*r['mae']:.0f} meV  "
              f"rho {r['spearman']:.2f}  cov90 raw {r['cov90_raw']:.2f} "
              f"own-val {r['cov90_cal']:.2f} (s={s_val:.2f})  "
              f"random-val {r['cov90_idcal']:.2f} (s={s_id:.2f})", flush=True)

    res = pd.DataFrame(recs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(f"{a.out}_{a.model}_{a.target}.csv", index=False)

    def ci(r, k, scale=1.0, fmt="{:.2f}"):
        f = lambda x: fmt.format(scale * x)  # noqa: E731
        return f"{f(r[k])} [{f(r[k+'_lo'])}, {f(r[k+'_hi'])}]"

    lines = [f"## {a.model} deep ensemble, {a.target.upper()} (test sets, 95% bootstrap CI)", "",
             "| Split | K | Ensemble MAE, meV | Member MAE, meV | Mean σ, meV | "
             "Spearman ρ(|err|, σ) | AUROC worst 10% | 90% coverage, raw | "
             "90% coverage, calibrated on random-split val | "
             "90% coverage, calibrated on own val |",
             "|---|---:|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        lines.append(
            f"| {r.split} | {r.n_members} | {ci(r,'mae',1e3,'{:.0f}')} | "
            f"{ci(r,'member_mae',1e3,'{:.0f}')} | {ci(r,'mean_sigma',1e3,'{:.0f}')} | "
            f"{ci(r,'spearman')} | {ci(r,'auroc_worst10')} | {ci(r,'cov90_raw')} | "
            f"{ci(r,'cov90_idcal')} | {ci(r,'cov90_cal')} |")
    lines += ["", f"Calibrated on random-split val: σ × {s_id:.2f} on every split "
              "(in-distribution calibration). Own val: one factor fitted on each "
              "split's val set; for the scaffold splits that val set is itself "
              "scaffold-shifted, so this is not in-distribution calibration there: " +
              ", ".join(f"{r.split} ×{r.val_scale:.2f}" for _, r in res.iterrows()) + "."]
    Path(f"{a.out}_{a.model}_{a.target}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), constrained_layout=True)
    colors = dict(random="#4C72B0", scaffold_balanced="#55A868",
                  scaffold="#C44E52", size="#8172B2")
    levels = np.linspace(0.01, 0.99, 99)
    for split, (t, s_val) in curves.items():
        y, mu, sg = t.y_true.to_numpy(), t.mu.to_numpy(), t.sigma.to_numpy()
        rc = retention_curve(y, mu, sg, fracs=np.linspace(0.05, 1, 20))
        fr = [c["frac"] for c in rc]
        ax[0].plot(fr, [1e3 * c["mae"] for c in rc], color=colors[split], label=split)
        ax[0].plot(fr, [1e3 * c["oracle"] for c in rc], color=colors[split], ls=":", lw=1)
        cov = coverage(y, mu, s_id * sg, levels)
        ax[1].plot(levels, [cov[lv] for lv in levels], color=colors[split], label=split)
    ax[0].set(xlabel="Fraction of test molecules kept (most confident first)",
              ylabel="MAE of kept molecules (meV)",
              title="Retention: solid = by σ, dotted = oracle")
    ax[1].plot([0, 1], [0, 1], color="0.5", lw=1, ls="--")
    ax[1].set(xlabel="Expected coverage", ylabel="Observed coverage",
              title="Calibration, σ scaled on random-split val",
              xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax[0].legend(frameon=False, fontsize=8)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{a.fig}_{a.model}_{a.target}.png", dpi=200)
    print(f"figure: {a.fig}_{a.model}_{a.target}.png")


if __name__ == "__main__":
    main()
