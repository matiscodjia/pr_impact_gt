#!/usr/bin/env python3
"""Layer map of the convention gap (lightning talk 2), from results/convention/floor*.csv.

Each U-Net stage is coloured by  ratio = cross / floor  (dissimilarity between networks of
different conventions / between networks of the same convention): at or below 1 (the seed
floor) the lightest tone, darker as the ratio grows. Solid border: the gap is robust
(95 % bootstrap interval above 0 AND positive in both folds); dashed: not robust.

    python analysis/figures_lt2_layers.py
Outputs: report/isbi/lightning/lt2/{layer_map.pdf, floor_curve.pdf}
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch

OUT = "report/isbi/lightning/lt2"
L = [f"enc{i}" for i in range(6)] + [f"dec{i}" for i in range(5)]
LEVEL = {**{f"enc{i}": i for i in range(6)}, **{f"dec{i}": 4 - i for i in range(5)}}
CMAP = LinearSegmentedColormap.from_list("conv", ["#FDF1E8", "#F4A36C", "#D55E00", "#7A2E00"])
FLOOR_COLOR = "#F3F4F6"
import lt2_style  # noqa: E402
lt2_style.apply(12)


def fr(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def pos(layer):
    lv = LEVEL[layer]
    if layer == "enc5":
        return 4.0, -5 * 1.0
    if layer.startswith("enc"):
        return 0.55 * lv, -lv * 1.0
    return 8.0 - 0.55 * lv, -lv * 1.0


def robust_flags(pairs):
    g = pairs.groupby(["measure", "layer", "fold", "kind"]).value.mean().unstack("kind")
    g = (g.cross - g.same).unstack("fold")
    return (g > 0).all(axis=1)


def draw(ax, d, rob, title, vmax):
    norm = Normalize(1.0, vmax)
    for a, b in zip(L[:-1], L[1:]):
        if a == "enc5" or b == "dec0" or a.startswith("enc") == b.startswith("enc"):
            (x0, y0), (x1, y1) = pos(a), pos(b)
            ax.plot([x0, x1], [y0, y1], color="#9AA3AE", lw=2.5, zorder=1)
    (x0, y0), (x1, y1) = pos("enc5"), pos("dec0")
    ax.plot([x0, x1], [y0, y1], color="#9AA3AE", lw=2.5, zorder=1)
    for i in range(5):
        (x0, y0), (x1, y1) = pos(f"enc{i}"), pos(f"dec{4 - i}")
        ax.plot([x0, x1], [y0, y1], color="#D0D5DC", lw=1.5, ls=(0, (4, 4)), zorder=0)
    for layer in L:
        x, y = pos(layer)
        r = d.loc[layer, "ratio"]
        col = FLOOR_COLOR if r <= 1 else CMAP(norm(min(r, vmax)))
        ok = bool(rob[layer]) and d.loc[layer, "lo"] > 0
        ax.add_patch(FancyBboxPatch((x - 0.62, y - 0.36), 1.24, 0.72,
                                    boxstyle="round,pad=0,rounding_size=0.15", fc=col,
                                    ec="#14181F" if ok else "#8A94A3", lw=2.2 if ok else 1.4,
                                    ls="-" if ok else (0, (3, 2)), zorder=3))
        dark = r > 1 and norm(r) > 0.55
        tc = "white" if dark else "#14181F"
        ax.text(x, y + 0.11, layer, ha="center", va="center", fontsize=12, fontweight="bold",
                color=tc, zorder=4)
        ax.text(x, y - 0.16, f"×{fr(r)}", ha="center", va="center", fontsize=11,
                color=tc if ok else "#5B6472", zorder=4)
    ax.text(-0.3, 0.75, "entrée", ha="center", fontsize=11, color="#4B5563")
    ax.text(8.3, 0.75, "sortie", ha="center", fontsize=11, color="#4B5563")
    ax.text(1.0, -5.0, "encodeur", ha="center", fontsize=12, color="#4B5563", style="italic")
    ax.text(7.0, -5.0, "décodeur", ha="center", fontsize=12, color="#4B5563", style="italic")
    ax.set_xlim(-1.0, 9.0); ax.set_ylim(-5.6, 1.1); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=14, pad=6)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    cb = plt.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, aspect=40)
    step = 0.25 if vmax > 1.3 else 0.05
    ticks = np.arange(1, vmax + 1e-9, step)
    cb.set_ticks(ticks, labels=[f"×{fr(t)}" for t in ticks])
    cb.set_label("écart entre conventions / plancher de graine (×1 = plancher)", fontsize=11)


def main():
    f = pd.read_csv("results/convention/floor.csv").set_index(["measure", "layer"])
    pairs = pd.read_csv("results/convention/floor_pairs.csv")
    rob = robust_flags(pairs)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, (m, title) in zip(axes, [("1-CKA", "1 − CKA"), ("Procrustes", "distance de Procrustes")]):
        d = f.loc[m].reindex(L)
        draw(ax, d, rob.loc[m], title, vmax=float(np.ceil(d.ratio.max() * 20) / 20) if d.ratio.max() < 1.3 else 1.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/layer_map.pdf", transparent=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(L))
    for ax, (m, title) in zip(axes, [("1-CKA", "1 − CKA"), ("Procrustes", "distance de Procrustes")]):
        d = f.loc[m].reindex(L)
        ax.plot(x, d.floor, "o-", color="#8A94A3", lw=2.5, label="même convention (plancher)")
        ax.plot(x, d.cross, "o-", color="#D55E00", lw=2.5, label="conventions différentes")
        ax.set_xticks(x, L, rotation=45); ax.set_title(title)
        ax.set_ylabel("écart entre deux réseaux")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/floor_curve.pdf", transparent=True)


if __name__ == "__main__":
    main()
