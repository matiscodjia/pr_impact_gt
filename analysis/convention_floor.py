#!/usr/bin/env python3
"""Same-convention floor vs cross-convention gap, layer by layer (CKA and Procrustes).

Design: one couple of networks per convention, differing only by the seed.
    convention A (R*)        : M0, M0_s1
    convention B (omission)  : M1, M1_s1
R* is one annotation convention among others, not "the truth".

For each layer:
    floor = mean dissimilarity of the same-convention pairs   (M0-M0_s1, M1-M1_s1)
    cross = mean dissimilarity of the cross pairs             (M0-M1, M0-M1_s1, M0_s1-M1, M0_s1-M1_s1)
    gap   = cross - floor     (> 0: networks of different conventions differ more)
Dissimilarity: 1 - CKA (Kornblith 2019) and the orthogonal Procrustes distance (Ding 2021).
Folds 0 and 1 have their own networks: each fold gives one floor and one cross; the two
folds are averaged.

Uncertainty: 95 % interval of the gap by bootstrap over the validation CASES (the points of
a resampled case are kept together), redone in each fold. It covers the choice of the points,
NOT the seed variability: that one needs more networks per convention (M0_s2, M1_s2, ...).

    python analysis/convention_floor.py                 # reads results/cka/
Outputs: results/convention/floor.csv, results/convention/floor.png
"""
import argparse
import os

import numpy as np
import pandas as pd

LAYERS = [f"enc{i}" for i in range(6)] + [f"dec{i}" for i in range(5)]
A, B = ("M0", "M0_s1"), ("M1", "M1_s1")
SAME = [A, B]
CROSS = [(a, b) for a in A for b in B]


def cka_dis(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return 1 - np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))


def procrustes(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    X, Y = X / np.linalg.norm(X), Y / np.linalg.norm(Y)
    return 2 - 2 * np.linalg.svd(X.T @ Y, compute_uv=False).sum()


MEASURES = {"1-CKA": cka_dis, "Procrustes": procrustes}


def pair_values(F, idx, layer, fn):
    """dissimilarity of every same and cross pair, on the points idx"""
    g = {m: F[f"{m}__{layer}"][idx].astype(np.float64) for m in A + B}
    same = [fn(g[a], g[b]) for a, b in SAME]
    cross = [fn(g[a], g[b]) for a, b in CROSS]
    return same, cross


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/cka")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--out", default="results/convention")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    data = {}
    for f in args.folds:
        F = np.load(os.path.join(args.src, f"features_f{f}.npz"))
        P = pd.read_csv(os.path.join(args.src, f"patches_f{f}.csv"))
        by_case = [np.where(P.case.to_numpy() == c)[0] for c in P.case.unique()]
        data[f] = (F, by_case, np.arange(len(P)))

    rows, raw = [], []
    for name, fn in MEASURES.items():
        for layer in LAYERS:
            floors, crosses = [], []
            for f, (F, by_case, all_idx) in data.items():
                s, c = pair_values(F, all_idx, layer, fn)
                floors.append(np.mean(s)); crosses.append(np.mean(c))
                raw += [dict(measure=name, layer=layer, fold=f, pair=f"{a}-{b}", kind="same", value=v)
                        for (a, b), v in zip(SAME, s)]
                raw += [dict(measure=name, layer=layer, fold=f, pair=f"{a}-{b}", kind="cross", value=v)
                        for (a, b), v in zip(CROSS, c)]
            boot = []
            for _ in range(args.n_boot):
                g = []
                for f, (F, by_case, _) in data.items():
                    pick = rng.integers(0, len(by_case), len(by_case))
                    idx = np.concatenate([by_case[k] for k in pick])
                    s, c = pair_values(F, idx, layer, fn)
                    g.append(np.mean(c) - np.mean(s))
                boot.append(np.mean(g))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            floor, cross = np.mean(floors), np.mean(crosses)
            rows.append(dict(measure=name, layer=layer, floor=floor, cross=cross,
                             gap=cross - floor, lo=lo, hi=hi, ratio=cross / floor,
                             significant=bool(lo > 0)))
            print(f"{name:10} {layer}  floor {floor:.4f}  cross {cross:.4f}  "
                  f"gap {cross - floor:+.4f} [{lo:+.4f}; {hi:+.4f}]", flush=True)
    out = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    out.round(5).to_csv(os.path.join(args.out, "floor.csv"), index=False)
    pd.DataFrame(raw).round(5).to_csv(os.path.join(args.out, "floor_pairs.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(LAYERS))
    for ax, name in zip(axes, MEASURES):
        d = out[out.measure == name].set_index("layer").reindex(LAYERS)
        ax.plot(x, d.floor, "o-", color="#9AA3AE", lw=2.5, label="same convention (floor)")
        ax.plot(x, d.cross, "o-", color="#C8102E", lw=2.5, label="different conventions")
        for i, l in enumerate(LAYERS):
            if d.loc[l, "significant"]:
                ax.annotate("*", (i, d.loc[l, "cross"]), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=18)
        ax.set_xticks(x, LAYERS, rotation=45)
        ax.set_ylabel(f"{name} (higher = more different)")
        ax.set_title(f"{name}: * = gap > 0, 95 % bootstrap over cases")
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "floor.png"), dpi=150)
    print(f"-> {args.out}/floor.csv, floor.png")


if __name__ == "__main__":
    main()
