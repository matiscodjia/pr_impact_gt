#!/usr/bin/env python3
"""Motivation figure of lightning talk 2: a branch absent from R*, found by M0 only.

Same view as annotation_gap in figures/ct_slices.py (PARSE_0039, slice 198), with the two
models of the talk only: M0 (trained on R*) and M1 (trained with the omission convention),
their out-of-fold predictions coloured against R*. The per-case HD95 / NSD@2 against R* come
from results/metrics.csv (GT_star, out-of-fold).

    python analysis/figures_lt2_branch.py
Output: report/isbi/lightning/lt2/branche.pdf
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import label

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "figures"))
import ct_slices as cs  # noqa: E402

OUT = "report/isbi/lightning/lt2"
MODELS = {"M0_Star": "M0 (entraîné sur R*)", "M1_Omission": r"M1 (entraîné sur R$^{-}$)"}


def main():
    case, z, centre, half = cs.VIEW_GAP
    ct, spacing = cs.slice_of(case, z)
    g = cs.grey(cs.crop(ct, centre, half))
    star = cs.crop(cs.slice_of(case, z, "GT_star")[0], centre, half)
    preds = {m: cs.crop(cs.slice_of(case, z, model=m)[0], centre, half) for m in MODELS}
    lab, _ = label(preds["M0_Star"] & ~star & ~preds["M1_Omission"], structure=np.ones((3, 3)))
    target = np.argwhere(lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1).mean(0)

    m = pd.read_csv("results/metrics.csv")
    m = m[(m.case == case) & (m.scenario == "GT_star") & (m.eval_kind == "oof")
          & (m.dataset == 100) & m.model.isin(MODELS)]
    m = m.sort_values("eval_ts").drop_duplicates("model", keep="last").set_index("model")

    import lt2_style
    lt2_style.apply(12)
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.7), gridspec_kw=dict(wspace=0.04))
    cs.show(axes[0], cs.paint(g, []), "Scanner")
    cs.show(axes[1], cs.paint(g, [(star, cs.MASK)]), "Annotation R*")
    for ax, (k, title) in zip(axes[2:], MODELS.items()):
        p = preds[k]
        cs.show(ax, cs.paint(g, [(p & star, cs.MASK), (p & ~star, cs.REMOVED), (star & ~p, cs.ADDED)]),
                title)
        txt = f"contre R* : HD95 {m.loc[k, 'hd95']:.2f} mm\nNSD@2 {m.loc[k, 'nsd']:.3f}".replace(".", ",")
        ax.text(0.5, -0.05, txt, linespacing=1.3,
                transform=ax.transAxes, ha="center", va="top", fontsize=11,
                fontweight="bold" if k == "M0_Star" else "normal")
    for ax in axes:
        cs.arrow(ax, target, 2 * half)
    cs.scale_bar(axes[0], 10, spacing[0], 2 * half)
    fig.legend(handles=[Patch(color=cs.MASK, label="conforme à l'annotation"),
                        Patch(color=cs.REMOVED, label="segmenté, absent de l'annotation (erreur)"),
                        Patch(color=cs.ADDED, label="annoté, manqué (erreur)")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.27)
    fig.savefig(os.path.join(OUT, "branche.pdf"), transparent=True)
    print(m[["hd95", "nsd"]])


if __name__ == "__main__":
    main()
