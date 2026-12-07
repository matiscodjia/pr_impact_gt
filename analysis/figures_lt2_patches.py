#!/usr/bin/env python3
"""Real CT views of the analysed points (lightning talk 2).

Patch centres come from results/cka/patches_f*.csv (preprocessed-grid coordinates, written by
analysis/cka_layers.py). CT and R* are read from nnUNet_preprocessed; R- (omission) is the
raw label resampled in-plane to the preprocessed grid (nearest neighbour; checked: Dice 0.987
between resampled raw R* and preprocessed R* on PARSE_0010).

    python analysis/figures_lt2_patches.py --candidates      # contact sheet to choose
    python analysis/figures_lt2_patches.py --pick trunk:12 medium:3 thin:5 lung:1
"""
import argparse
import os

import blosc2
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom

PRE = "nnUNet_data/nnUNet_preprocessed/Dataset100_PARSE/nnUNetPlans_3d_fullres"
RAW = "nnUNet_data/nnUNet_raw/Dataset100_PARSE"
CLASSES = ["trunk", "medium", "thin", "lung"]
HALF = 32
FG_MEAN, FG_STD = 46.14, 300.28          # CTNormalization of the plans


def load(case):
    ct = blosc2.open(f"{PRE}/{case}.b2nd")[:][0] * FG_STD + FG_MEAN
    star = blosc2.open(f"{PRE}/{case}_seg.b2nd")[:][0] > 0
    om = np.asarray(nib.load(f"{RAW}/labelsTr_GT_minus_omission/{case}.nii.gz").dataobj)
    om = om.transpose(2, 1, 0) > 0
    om = zoom(om.astype(np.uint8), np.array(star.shape) / np.array(om.shape), order=0) > 0
    return ct, star, om


def view(ax, ct, star, om, z, y, x, half=HALF, marker=True):
    sl = (z, slice(y - half, y + half), slice(x - half, x + half))
    ax.imshow(np.clip(ct[sl], -1000, 600), cmap="gray", vmin=-1000, vmax=600)
    ax.contour(star[sl], levels=[0.5], colors="#009E73", linewidths=1.6)
    rem = star[sl] & ~om[sl]
    if rem.any():
        ax.contour(rem, levels=[0.5], colors="#D55E00", linewidths=1.8)
    if marker:
        ax.plot(half, half, "+", color="#F0E442", ms=14, mew=2.5)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--pick", nargs="*", default=[])
    ap.add_argument("--out", default="report/isbi/lightning/lt2")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = pd.read_csv(f"results/cka/patches_f{args.fold}.csv").reset_index(drop=True)
    cache = {}

    def get(case):
        if case not in cache:
            cache[case] = load(case)
        return cache[case]

    if args.candidates:
        cases = P.case.unique()[:3]
        Q = P[P.case.isin(cases)]
        fig, axes = plt.subplots(4, 10, figsize=(20, 8.4))
        for i, cls in enumerate(CLASSES):
            rows = Q[Q.cls == cls].head(10)
            for j, ax in enumerate(axes[i]):
                ax.axis("off")
                if j < len(rows):
                    r = rows.iloc[j]
                    view(ax, *get(r.case), r.z, r.y, r.x)
                    ax.set_title(f"{cls}:{rows.index[j]}", fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{args.out}/candidates.png", dpi=80)
        return

    names = {"trunk": "tronc", "medium": "branche moyenne", "thin": "branche fine", "lung": "poumon"}
    picks = dict(p.split(":") for p in args.pick)
    import lt2_style
    lt2_style.apply(13)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, cls in zip(axes, CLASSES):
        r = P.loc[int(picks[cls])]
        view(ax, *get(r.case), r.z, r.y, r.x)
        ax.set_title(names[cls])
        # single thumbnails for the pipeline diagram
        f2, a2 = plt.subplots(figsize=(2, 2))
        view(a2, *get(r.case), r.z, r.y, r.x)
        a2.set_position([0, 0, 1, 1])
        f2.savefig(f"{args.out}/thumb_{cls}.png", dpi=400)
        plt.close(f2)
    mm = 2 * HALF * 0.65625
    axes[0].plot([4, 4 + 10 / 0.65625], [2 * HALF - 5] * 2, color="white", lw=3)
    axes[0].text(4 + 5 / 0.65625, 2 * HALF - 8, "10 mm", color="white", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{args.out}/patches.pdf", transparent=True)
    print(f"window {mm:.0f} mm")


if __name__ == "__main__":
    main()
