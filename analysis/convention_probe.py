#!/usr/bin/env python3
"""Is the annotation convention identifiable inside the network, and at which layer?

Reads the features already extracted by analysis/cka_layers.py (results/cka/features_f*.npz,
patches_f*.csv, cka_f*.csv for the convention of each model). CPU only, a few minutes.

Question: do networks trained on R* (M0, M0_s1) and on the omission convention
(M1, M1_s1, M1rep, M1rep_s1) differ, at a given layer, MORE than networks of the same
convention (seed variation)?

Three published instruments, same test:
  1. linear CKA                      Kornblith et al., ICML 2019
  2. orthogonal Procrustes distance  Ding, Denain & Steinhardt, NeurIPS 2021
     (d = 2 - 2 ||X^T Y||_*, X, Y centred and of unit Frobenius norm; their benchmark finds
     CKA insensitive to changes outside the top principal components, Procrustes less so)
  3. linear probes                   Alain & Bengio, arXiv 1610.01644
     per model and layer, logistic regression, cross-validated by case (GroupKFold):
       thin_vs_lung    thin branch removed in R- vs lung parenchyma
       thin_vs_medium  thin branch removed in R- vs medium branch (kept)
     score = balanced accuracy.

Test (identical for the three): exact permutation test on the convention labels of the
models. Per fold, the 2 "R*" labels are placed on 2 of the 6 models in every possible way
(15), both folds together give 225 assignments. Statistic, summed over folds:
  CKA          mean(same-convention pairs) - mean(cross pairs)      (cross pairs less similar)
  Procrustes   mean(cross pairs) - mean(same-convention pairs)      (cross pairs more distant)
  probes       |mean(R* models) - mean(omission models)|
p = share of the 225 assignments whose statistic >= the observed one (smallest p = 1/225).
Holm correction over the 11 layers, per instrument and subset.

Written before the computation -- possible outcomes:
  a. no instrument separates the conventions at any layer: not identifiable with these tools;
  b. Procrustes and/or probes separate, CKA does not: identifiable, CKA too coarse (Ding 2021);
  c. the separation exists only in some layers: those layers are where the convention lives.
  For thin_vs_lung, a probe near 1.0 for every model means the task is too easy to say
  anything (ceiling); this is reported, not interpreted.

    python analysis/convention_probe.py                 # folds found in results/cka
    python analysis/convention_probe.py --folds 0 1

Outputs: results/convention/{pairs.csv, probes.csv, tests.csv, convention_tests.png}
"""
import argparse
import glob
import itertools
import os
import re

import numpy as np
import pandas as pd

LAYERS = [f"enc{i}" for i in range(6)] + [f"dec{i}" for i in range(5)]
PROBES = {"thin_vs_lung": ("thin", "lung"), "thin_vs_medium": ("thin", "medium")}


# ---------------------------------------------------------------- similarity measures
def _unit(X):
    X = X - X.mean(0)
    return X / (np.linalg.norm(X) + 1e-12)


def linear_cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2
                 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


def procrustes(X, Y):
    X, Y = _unit(X.astype(np.float64)), _unit(Y.astype(np.float64))
    return float(2 - 2 * np.linalg.svd(X.T @ Y, compute_uv=False).sum())


# ---------------------------------------------------------------- probes
def probe_score(F, y, groups, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(F, y, groups):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=1.0, max_iter=5000, random_state=seed))
        clf.fit(F[tr], y[tr])
        pred[te] = clf.predict(F[te])
    return float(balanced_accuracy_score(y, pred))


# ---------------------------------------------------------------- data
def load_fold(fold, src):
    z = np.load(os.path.join(src, f"features_f{fold}.npz"))
    patches = pd.read_csv(os.path.join(src, f"patches_f{fold}.csv"))
    cka = pd.read_csv(os.path.join(src, f"cka_f{fold}.csv"))
    conv = dict(zip(cka.model_a, cka.conv_a)) | dict(zip(cka.model_b, cka.conv_b))
    models = sorted({k.split("__")[0] for k in z.keys()})
    missing = [m for m in models if m not in conv]
    if missing:
        raise SystemExit(f"fold {fold}: convention unknown for {missing}")
    feats = {(m, l): z[f"{m}__{l}"] for m in models for l in LAYERS}
    n = len(patches)
    if any(v.shape[0] != n for v in feats.values()):
        raise SystemExit(f"fold {fold}: features and patches_f{fold}.csv disagree on n")
    return patches, feats, models, conv


# ---------------------------------------------------------------- permutation test
def assignments(models, n_ref):
    """every way to give the reference label (R*) to n_ref of the models"""
    return [set(c) for c in itertools.combinations(models, n_ref)]


def pair_stat(df, ref_set, sign):
    a_ref, b_ref = df.model_a.isin(ref_set), df.model_b.isin(ref_set)
    cross = a_ref != b_ref
    return sign * (df.value[cross].mean() - df.value[~cross].mean())


def perm_test(per_fold, stat_fn):
    """per_fold: {fold: (data, models, observed_ref_set)} -> (observed, p, n_assignments)"""
    folds = sorted(per_fold)
    obs = sum(stat_fn(per_fold[f][0], per_fold[f][2]) for f in folds)
    per = [[stat_fn(per_fold[f][0], s) for s in assignments(per_fold[f][1], len(per_fold[f][2]))]
           for f in folds]
    null = [sum(c) for c in itertools.product(*per)]
    p = float(np.mean([v >= obs - 1e-12 for v in null]))
    return obs, p, len(null)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/cka")
    ap.add_argument("--out", default="results/convention")
    ap.add_argument("--folds", type=int, nargs="*")
    args = ap.parse_args()
    folds = args.folds if args.folds is not None else sorted(
        int(re.search(r"f(\d+)", p).group(1))
        for p in glob.glob(os.path.join(args.src, "features_f*.npz")))
    os.makedirs(args.out, exist_ok=True)

    pair_rows, probe_rows, meta = [], [], {}
    for fold in folds:
        patches, feats, models, conv = load_fold(fold, args.src)
        ref = {m for m in models if conv[m] == "R*"}
        meta[fold] = (models, ref)
        print(f"fold {fold}: {len(patches)} patches; R* = {sorted(ref)}; "
              f"omission = {sorted(set(models) - ref)}", flush=True)
        subsets = {"all": np.ones(len(patches), bool), "thin": (patches.cls == "thin").to_numpy()}
        for layer in LAYERS:
            for a, b in itertools.combinations(models, 2):
                for sub, mask in subsets.items():
                    X, Y = feats[(a, layer)][mask], feats[(b, layer)][mask]
                    base = dict(fold=fold, layer=layer, subset=sub, model_a=a, model_b=b,
                                pair="cross" if (a in ref) != (b in ref) else "same")
                    pair_rows.append(base | dict(instrument="cka", value=linear_cka(X, Y)))
                    pair_rows.append(base | dict(instrument="procrustes", value=procrustes(X, Y)))
            for task, (c1, c0) in PROBES.items():
                m = patches.cls.isin([c1, c0]).to_numpy()
                y = (patches.cls[m] == c1).astype(int).to_numpy()
                g = patches.case[m].to_numpy()
                for model in models:
                    probe_rows.append(dict(fold=fold, layer=layer, task=task, model=model,
                                           convention=conv[model], n=int(m.sum()),
                                           balanced_acc=probe_score(feats[(model, layer)][m], y, g)))
            print(f"  {layer} done", flush=True)
    pairs, probes = pd.DataFrame(pair_rows), pd.DataFrame(probe_rows)
    pairs.round(5).to_csv(os.path.join(args.out, "pairs.csv"), index=False)
    probes.round(4).to_csv(os.path.join(args.out, "probes.csv"), index=False)

    tests = []
    for instrument, sign in [("cka", -1), ("procrustes", +1)]:
        for sub in ["all", "thin"]:
            rows = []
            for layer in LAYERS:
                d = pairs[(pairs.instrument == instrument) & (pairs.subset == sub)
                          & (pairs.layer == layer)]
                per = {f: (d[d.fold == f], meta[f][0], meta[f][1]) for f in folds}
                obs, p, n = perm_test(per, lambda df, s: pair_stat(df, s, sign))
                same = d[d.pair == "same"].value.mean()
                cross = d[d.pair == "cross"].value.mean()
                rows.append(dict(instrument=instrument, subset=sub, layer=layer, same=same,
                                 cross=cross, statistic=obs, p=p, n_assignments=n))
            for r, ph in zip(rows, holm([r["p"] for r in rows])):
                r["p_holm"] = ph
            tests += rows
    for task in PROBES:
        rows = []
        for layer in LAYERS:
            d = probes[(probes.task == task) & (probes.layer == layer)]

            def stat(df, s):
                return abs(df[df.model.isin(s)].balanced_acc.mean()
                           - df[~df.model.isin(s)].balanced_acc.mean())
            per = {f: (d[d.fold == f], meta[f][0], meta[f][1]) for f in folds}
            obs, p, n = perm_test(per, stat)
            rows.append(dict(instrument="probe", subset=task, layer=layer,
                             same=d[d.convention == "R*"].balanced_acc.mean(),       # R* models
                             cross=d[d.convention != "R*"].balanced_acc.mean(),      # omission
                             statistic=obs, p=p, n_assignments=n))
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = ph
        tests += rows
    tests = pd.DataFrame(tests)
    tests.round(4).to_csv(os.path.join(args.out, "tests.csv"), index=False)
    print("\nCKA / Procrustes: same = mean over same-convention pairs, cross = mean over cross "
          "pairs.\nProbes: same = mean over R* models, cross = mean over omission models.")
    print(tests.round(4).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("cka", "all"), ("cka", "thin"), ("procrustes", "all"), ("procrustes", "thin"),
              ("probe", "thin_vs_lung"), ("probe", "thin_vs_medium")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    x = np.arange(len(LAYERS))
    for ax, (ins, sub) in zip(axes.T.ravel(), panels):
        if ins == "probe":
            d = probes[probes.task == sub]
            for model in d.model.unique():
                dm = d[d.model == model].groupby("layer").balanced_acc.mean().reindex(LAYERS)
                ref = d[d.model == model].convention.iloc[0] == "R*"
                ax.plot(x, dm, color="#1A5FD6" if ref else "#C8102E", alpha=0.8,
                        label="R* models" if ref else "omission models")
            ax.set_ylabel("balanced accuracy")
        else:
            d = pairs[(pairs.instrument == ins) & (pairs.subset == sub)]
            for (f, a, b), g in d.groupby(["fold", "model_a", "model_b"]):
                g = g.set_index("layer").reindex(LAYERS)
                cross = g.pair.iloc[0] == "cross"
                ax.plot(x, g.value, color="#C8102E" if cross else "#9AA3AE", alpha=0.7,
                        label="cross pairs" if cross else "same-convention pairs")
            ax.set_ylabel(ins)
        t = tests[(tests.instrument == ins) & (tests.subset == sub)].set_index("layer")
        for i, layer in enumerate(LAYERS):
            if t.loc[layer, "p_holm"] < 0.05:
                ax.annotate("*", (i, 1.0), xycoords=("data", "axes fraction"),
                            ha="center", va="top", fontsize=16)
        h, lab = ax.get_legend_handles_labels()
        uniq = dict(zip(lab, h))
        ax.legend(uniq.values(), uniq.keys(), fontsize=8)
        ax.set_title(f"{ins} — {sub}   (* = p_Holm < 0.05)")
        ax.set_xticks(x, LAYERS, rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "convention_tests.png"), dpi=150)
    print(f"-> {args.out}/")


if __name__ == "__main__":
    main()
