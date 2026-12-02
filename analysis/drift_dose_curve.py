#!/usr/bin/env python3
"""Curve "training bias mu -> performance on the clean reference R*" (slide 6 of the talk).

Question (open, two outcomes written before the data):
  A. a little boundary noise helps (augmentation: some mu does BETTER than M0 on R*,
     beyond the seed floor), then performance drops past a threshold;
  B. the cost starts at once: no mu does better than M0, performance only decreases.

Models (all scored on R*, out-of-fold, same folds as M0):
  M0_Star            no noise                       (results/metrics.csv)
  M0_Star_s1         M0, another seed -> the FLOOR  (results_seeds/M0_Star_s1)
  M2fix_Drift_mu0    boundary_drift mu = 0          (results_seeds/M2fix_Drift_mu0)
  Dose_mu<TAG>       boundary_drift mu != 0         (results_seeds/Dose_mu<TAG>)

For each model and metric: per-case paired difference with M0 (same case, same fold),
mean, 95 % bootstrap interval over cases, Wilcoxon p (uncorrected). The floor is the same
quantity for M0_s1 - M0: a difference inside the floor's interval is not distinguishable
from training noise. A point is called "better" / "worse" only when its interval excludes
0 AND its mean lies outside the floor's interval.

    python analysis/drift_dose_curve.py            # all folds available for each model
    python analysis/drift_dose_curve.py --folds 0 1

Outputs: results/drift_dose_curve.csv, results/figures/drift_dose_curve.png.
The volume change actually applied to the training labels (noise_manifest.json of each
fold) is added when nnUNet_results is reachable.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = {  # name -> +1 if higher is better, -1 if lower is better, 0 = signed quantity
    "hd95": -1, "nsd": +1, "nsd05": +1, "cldice": +1, "betti0": -1, "volume_delta": 0,
}
TRAINER_OF = {"M2fix_Drift_mu0": "nnUNetTrainerDriftMu0Fixed"}


def mu_of(model):
    if model == "M2fix_Drift_mu0":
        return 0.0
    m = re.fullmatch(r"Dose_mu([PM])(\d{3})", model)
    return None if not m else (1 if m.group(1) == "P" else -1) * int(m.group(2)) / 100


def load():
    frames = [pd.read_csv("results/metrics.csv")]
    frames += [pd.read_csv(p) for p in glob.glob("results_seeds/*/metrics.csv")]
    df = pd.concat(frames, ignore_index=True)
    df = df[(df.scenario == "GT_star") & (df.eval_kind == "oof") & (df.dataset == 100)]
    # each results_seeds/<model>/metrics.csv scores EVERY model of its campaign: one row per
    # (model, fold, case), the most recent scoring
    return (df.sort_values("eval_ts")
              .drop_duplicates(["model", "fold", "case"], keep="last"))


def paired(df, model, folds, metric, rng, n_boot=2000):
    a = df[(df.model == model) & df.fold.isin(folds)].set_index(["fold", "case"])[metric]
    b = df[(df.model == "M0_Star") & df.fold.isin(folds)].set_index(["fold", "case"])[metric]
    d = (a - b).dropna()
    if len(d) < 5:
        return None
    v = d.to_numpy()
    boot = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
    p = wilcoxon(v).pvalue if np.any(v != 0) else 1.0
    return dict(n=len(v), delta=v.mean(), lo=np.percentile(boot, 2.5),
                hi=np.percentile(boot, 97.5), p=p)


def label_change(trainer, folds):
    res = os.environ.get("nnUNet_results", "nnUNet_data/nnUNet_results")
    vals = []
    for f in folds:
        p = os.path.join(res, "Dataset100_PARSE", f"{trainer}__nnUNetPlans__3d_fullres",
                         f"fold_{f}", "noise_manifest.json")
        if os.path.exists(p):
            vc = json.load(open(p)).get("observed", {}).get("volume_change")
            if vc is not None:
                vals.append(vc)
    return float(np.mean(vals)) if vals else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", help="default: folds where the model exists")
    ap.add_argument("--out", default="results/drift_dose_curve.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    df = load()
    models = sorted({m for m in df.model.unique() if mu_of(m) is not None}, key=mu_of)
    if not models:
        raise SystemExit("no M2fix / Dose_mu* scores yet in results_seeds/")
    rows = []
    for model in ["M0_Star_s1", *models]:
        folds = args.folds or sorted(df[df.model == model].fold.unique())
        trainer = TRAINER_OF.get(model, "nnUNetTrainerDoseDriftMu" + model[len("Dose_mu"):])
        for metric, sign in METRICS.items():
            r = paired(df, model, folds, metric, rng)
            if r is None:
                continue
            rows.append(dict(model=model, mu=mu_of(model), folds=" ".join(map(str, folds)),
                             metric=metric, sign=sign,
                             label_volume_change=label_change(trainer, folds)
                             if model != "M0_Star_s1" else 0.0, **r))
    out = pd.DataFrame(rows)
    # verdict per point against the floor (M0_s1 - M0, same metric)
    floor = out[out.model == "M0_Star_s1"].set_index("metric")
    verdicts = []
    for _, r in out.iterrows():
        if r.model == "M0_Star_s1" or r.sign == 0 or r.metric not in floor.index:
            verdicts.append("")
            continue
        f = floor.loc[r.metric]
        beyond = not (f.lo <= r.delta <= f.hi)
        excl0 = r.lo > 0 or r.hi < 0
        if beyond and excl0:
            verdicts.append("better" if r.sign * r.delta > 0 else "worse")
        else:
            verdicts.append("within floor")
    out["verdict"] = verdicts
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.round(5).to_csv(args.out, index=False)
    print(out[["model", "mu", "metric", "n", "delta", "lo", "hi", "p", "verdict",
               "label_volume_change"]].round(4).to_string(index=False))
    better = out[out.verdict == "better"]
    print("\nPoints better than M0 beyond the floor:",
          "none (supports B so far)" if better.empty else
          ", ".join(f"{m} {k}" for m, k in zip(better.model, better.metric)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["hd95", "nsd", "cldice", "volume_delta"]
    fig, axes = plt.subplots(1, len(show), figsize=(5 * len(show), 4.2))
    for ax, metric in zip(axes, show):
        d = out[(out.metric == metric) & (out.model != "M0_Star_s1")].sort_values("mu")
        if metric in floor.index:
            f = floor.loc[metric]
            ax.axhspan(f.lo, f.hi, color="#9AA3AE", alpha=0.35, label="seed floor (M0_s1 − M0)")
        ax.axhline(0, color="#1A5FD6", ls="--", lw=1.5, label="M0 (no noise)")
        ax.errorbar(d.mu, d.delta, yerr=[d.delta - d.lo, d.hi - d.delta], color="#FF8A1F",
                    marker="o", lw=2.5, capsize=4)
        ax.set_xlabel("training bias μ")
        arrow = {-1: " (lower = better)", 1: " (higher = better)", 0: " (signed)"}[METRICS[metric]]
        ax.set_title(f"Δ {metric} vs M0 on R*{arrow}")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/drift_dose_curve.png", dpi=150)
    print("-> results/figures/drift_dose_curve.png")


if __name__ == "__main__":
    main()
