#!/usr/bin/env python3
"""2D CT views of the reference degradations, and of what they do to the scores of M0, for
a non-specialist audience (talks, posters).

Axial CT slices in grey levels (lung window, radiological convention: the patient's right
on the left of the image), masks drawn on top, and a plain-English caption under each
figure. Written to results/figures/slices/, PNG (300 dpi) and PDF:

  degradation_omission    GT_minus_omission   distal_omission r=2, p=0.3
  degradation_drift_neg   GT_minus_drift_neg  boundary_drift  r=1, p=0.5, mu=-0.5
  degradation_drift_pos   GT_minus_drift_pos  boundary_drift  r=1, p=0.5, mu=+0.5
      whole slice with the zoom box | clean mask GT* | degraded mask GT- | difference.
      Agreement of GT- with GT* on the whole 3D scan: results/reference_severity.csv.
  penalty_omission
      out-of-fold predictions of M0, M1 and M2 on one slice, coloured against GT* (top
      row) and against GT_minus_omission (bottom row). Per-case HD95, NSD@2mm and volume
      delta of the whole 3D scan, and the means over the 85 cases: results/metrics.csv.
  omission_simple
      three panels on the omission view: GT*, GT_minus_omission, and the prediction of M0
      over GT- (both / M0 only / GT- only). Whole-scan HD95 and NSD@2mm of M0 from
      results/metrics.csv.
  omission_simple_m0
      the same, with the prediction of M0 drawn alone in the third panel, not coloured
      against GT-.
  no_text/omission_simple, no_text/omission_simple_m0
      the two above without the title and the caption (panels, legend and scale bars only).
  annotation_gap
      a real (not simulated) gap of the annotation: a branch visible on the CT, touching the
      annotated tree, absent from GT*, that only M0 segments. M1 and M2 miss it like the
      annotation does and score better than M0 against GT* and against GT_minus_omission.
      no_text/annotation_gap: the same without the scores under the panels.
  annotation_gap_context
      for an expert reading of that branch (artery or vein?): the neighbouring axial slices
      and coronal / sagittal 4-mm MIP slabs through it, standard lung window, GT* and the
      branch drawn as outlines so that the vessel and the bronchi stay visible.
  omission_reversal
      the one-glance version for talks: reference, M0 and M2 (never trained with omission
      noise) on the penalty slice, against GT* and against GT_minus_omission, next to the
      rank of the three models over the 85 cases (results/rank_matrix.csv) and the FDR
      p-values of the reversals (results/rank_reversal_tests.csv).
  misalignment_drift
      the out-of-fold prediction of M0 on one slice, coloured against GT* and against the two
      drift references: an outline that matches GT* is off by the drift against GT-.
      Per-case NSD@0.5mm and volume delta, and the means over the 85 cases: results/metrics.csv.

Views, chosen with an exploratory scan of the 85 cases (best zoom window per case):
  - omission: PARSE_0009, slice 199, the window with the most omitted voxels of the case;
    a whole branching artery lies in the plane. Omission severity of this case: clDice
    0.890 (median of the 85: 0.880).
  - drift: PARSE_0009, slice 190, the window with the most voxels both removed at
    mu=-0.5 and added at mu=+0.5 (the two references share the patches and the field).
  - penalty: PARSE_0010, slice 156. One of the 23 cases where M0 is first of the three
    models against GT* and last against GT- on both HD95 and NSD@2mm (checked here);
    window with the most omitted voxels predicted by M0 and by neither M1 nor M2.
  - misalignment: PARSE_0042, slice 220. Among the 9 cases where the volume of M0 is within
    2 % of GT*, the window with the most voxels both removed at mu=-0.5 and added at
    mu=+0.5, penalised by the voxels where M0 disagrees with GT*; one artery in the plane.

    python figures/ct_slices.py [--out results/figures/slices]   # ~1 min
"""

from __future__ import annotations

import argparse
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle
from scipy.ndimage import label

from prgt.folds import case_fold_map

RAW = "nnUNet_data/nnUNet_raw/Dataset100_PARSE"
RES = "nnUNet_data/nnUNet_results/Dataset100_PARSE"
MODELS = {   # name in results/metrics.csv: (trainer, column title)
    "M0_Star": ("nnUNetTrainerStd", "M0: trained on clean labels"),
    "M1_Omission": ("nnUNetTrainerDegradedOmissionOnly", "M1: trained with omission noise"),
    "M2_Drift_mu0": ("nnUNetTrainerDriftMu0", "M2: trained with boundary noise"),
}
LEVEL, WIDTH = -400, 1200   # lung window (HU): dark parenchyma, contrast-filled vessels white

# (case, axial slice, zoom centre (row, col) on the displayed slice, zoom half-size in voxels)
VIEW_OMISSION = ("PARSE_0009.nii.gz", 199, (242, 163), 48)
VIEW_DRIFT = ("PARSE_0009.nii.gz", 190, (250, 203), 28)
VIEW_PENALTY = ("PARSE_0010.nii.gz", 156, (318, 132), 48)
VIEW_GAP = ("PARSE_0039.nii.gz", 198, (300, 150), 40)
VIEW_MISALIGN = ("PARSE_0042.nii.gz", 220, (192, 362), 30)

MASK, REMOVED, ADDED, ARROW = "#009E73", "#D55E00", "#56B4E9", "#F0E442"   # Okabe-Ito
ALPHA = 0.65
PT = 10
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "font.size": PT, "axes.titlesize": PT, "legend.fontsize": PT - 1, "pdf.fonttype": 42,
})
# PARSE labels the arteries only, and an annotation can miss a branch (see annotation_gap)
UNANNOTATED = "Only the pulmonary arteries are annotated: uncoloured bright vessels are veins or unannotated branches."
GT_STAR, GT_MINUS = "GT*", r"GT$^{-}$"   # Arial has no superscript minus; its asterisk is raised


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

def load(path):
    """Volume reoriented to RAS, and its voxel size (mm)."""
    img = nib.as_closest_canonical(nib.load(path))
    return np.asanyarray(img.dataobj), tuple(float(s) for s in img.header.get_zooms()[:3])


def axial(vol, z):
    """Axial slice z of a RAS volume, radiological display (patient's right on the left,
    anterior at the top)."""
    return vol[::-1, ::-1, z].T


def crop(img, centre, half):
    (r, c), n = centre, img.shape
    assert half <= r <= n[0] - half and half <= c <= n[1] - half, "zoom window outside the slice"
    return img[r - half:r + half, c - half:c + half]


def slice_of(case, z, scenario=None, model=None):
    """Axial slice z of the CT (scenario and model None), of a reference (scenario) or of
    the out-of-fold prediction of a model; masks as booleans."""
    if model is not None:
        trainer = MODELS[model][0]
        path = f"{RES}/{trainer}__nnUNetPlans__3d_fullres/fold_{case_fold_map()[case]}/validation/{case}"
    elif scenario is not None:
        path = f"{RAW}/labelsTr/{case}" if scenario == "GT_star" else f"{RAW}/labelsTr_{scenario}/{case}"
    else:
        path = f"{RAW}/imagesTr/{case.replace('.nii.gz', '_0000.nii.gz')}"
    vol, spacing = load(path)
    s = axial(vol, z)
    return (s.astype(np.float32) if scenario is None and model is None else s > 0), spacing


# ---------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------

def grey(ct, level=LEVEL, width=WIDTH):
    return np.clip((ct - (level - width / 2)) / width, 0, 1)


def paint(grey_img, layers):
    """RGB image: grey CT with the masks of layers [(mask, colour), ...] blended on top."""
    rgb = np.repeat(grey_img[..., None], 3, axis=2)
    for mask, colour in layers:
        rgb[mask] = (1 - ALPHA) * rgb[mask] + ALPHA * np.asarray(to_rgb(colour))
    return rgb


def show(ax, rgb, title=None):
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#777777")
    if title:
        ax.set_title(title, pad=4)


def scale_bar(ax, mm, pixel_mm, size):
    """White bar of mm millimetres at the bottom right of a size x size panel."""
    n = mm / pixel_mm
    x1, y = size * 0.95, size * 0.93
    ax.plot([x1 - n, x1], [y, y], color="white", linewidth=2.5, solid_capstyle="butt")
    ax.text(x1 - n / 2, y - size * 0.03, f"{mm:g} mm", color="white", ha="center", va="bottom",
            fontsize=PT - 1)


def overview(ax, ct, centre, half):
    """Whole axial slice, cropped to a square around the body, with the zoom box."""
    lab, _ = label(ct > -500)
    body = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    rows, cols = np.nonzero(body)
    side = min(max(np.ptp(rows), np.ptp(cols)) + 10, *ct.shape)   # the body can fill the field of view
    r0 = int(np.clip((rows.min() + rows.max() - side) // 2, 0, ct.shape[0] - side))
    c0 = int(np.clip((cols.min() + cols.max() - side) // 2, 0, ct.shape[1] - side))
    ax.imshow(grey(ct[r0:r0 + side, c0:c0 + side]), cmap="gray", vmin=0, vmax=1)
    ax.add_patch(Rectangle((centre[1] - half - c0, centre[0] - half - r0), 2 * half, 2 * half,
                           fill=False, edgecolor=ARROW, linewidth=1.4))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.03, 0.97, "R", color="white", transform=ax.transAxes, ha="left", va="top",
            fontsize=PT - 1)
    ax.text(0.97, 0.97, "L", color="white", transform=ax.transAxes, ha="right", va="top",
            fontsize=PT - 1)


LINE = PT * 1.38 / 72   # caption line height (inches)


def wrap(blocks, width_in):
    """blocks = [(text, bold), ...] -> one list of (line, bold) per block, wrapped to width_in."""
    chars = int(width_in * 72 / (PT * 0.50))   # ~0.50 em per character in Arial
    return [[(ln, bold) for ln in textwrap.wrap(text, chars,
                                                 subsequent_indent="   " if text.startswith("•") else "")]
            for text, bold in blocks]


def caption_height(blocks, width_in):
    wrapped = wrap(blocks, width_in)
    return sum(len(b) for b in wrapped) * LINE + len(wrapped) * 0.3 * LINE + 0.1


def caption(fig, x, y_top, width_in, blocks):
    """Text under the panels, from the top down, wrapped to width_in."""
    W, H = fig.get_size_inches()
    y = y_top - PT * 0.8 / 72   # first baseline; baselines keep superscripts from shifting a line
    for block in wrap(blocks, width_in):
        for ln, bold in block:
            fig.text(x / W, y / H, ln, va="baseline", ha="left", fontweight="bold" if bold else "normal")
            y -= LINE
        y -= LINE * 0.3


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

def degradation_text(kind, spacing, sev):
    """(title, caption blocks) of a degradation figure, from the case's voxel size and the
    agreement of GT- with GT* (row of reference_severity.csv)."""
    dv = 100 * sev["dV_ref_vs_star"]
    dv_text = f"{dv:+.1f}".replace("-", "−")
    if kind == "omission":
        title = "Simulated annotation error: thin distal branches omitted"
        blocks = [
            (f"• How it is made: every part of the arterial tree too narrow to hold a ball 5 voxels "
             f"wide (about {5 * spacing[0]:.1f} mm on this scan) is detected, and each such piece is "
             f"erased with a 30 % chance (parameters r = 2 voxels, p = 0.3).", False),
            ("• What it imitates: an annotator who skips the small peripheral branches.", False),
            (f"• How strong, on the whole 3D scan of this patient: {-dv:.1f} % of the vessel volume "
             f"erased; agreement of the centrelines with the clean mask clDice = "
             f"{sev['cldice_ref_vs_star']:.2f} (1 = identical). The noise level keeps clDice between "
             f"0.85 and 0.90 (0.88 on average over the 85 patients), i.e. closer to the clean mask "
             f"than the published expert-vs-expert agreement on vessel images (clDice 0.835).", False),
        ]
    else:
        amp = float(np.mean(spacing))   # r = 1 x mean voxel size
        inward = kind == "drift_neg"
        title = ("Simulated annotation error: vessel outline drawn too tight (μ = −0.5)" if inward
                 else "Simulated annotation error: vessel outline drawn too loose (μ = +0.5)")
        blocks = [
            (f"• How it is made: on half of the vessel surface, in smooth random patches (p = 0.5), "
             f"the outline is moved by {amp:.2f} mm × (μ + f): {amp:.2f} mm is the mean voxel size "
             f"(r = 1) and f a smooth random fluctuation of mean 0 and standard deviation 1. With "
             f"μ = {'−' if inward else '+'}0.5 the outline moves {'inward' if inward else 'outward'} "
             f"by {amp / 2:.2f} mm on average; the fluctuation still moves it "
             f"{'outward' if inward else 'inward'} in places "
             f"({'blue' if inward else 'orange'}). The other half of the outline is unchanged.", False),
            (f"• What it imitates: an annotator who consistently draws the vessels slightly too "
             f"{'thin' if inward else 'thick'}.", False),
            (f"• How strong, on the whole 3D scan of this patient: vessel volume {dv_text} %; "
             f"NSD@0.5mm = {sev['nsd05_ref_vs_star']:.2f}, i.e. {100 * sev['nsd05_ref_vs_star']:.0f} % "
             f"of the two outlines lie within 0.5 mm of each other.", False),
        ]
    return title, blocks


def degradation_figure(kind, scenario, view, severity, out):
    case, z, centre, half = view
    ct, spacing = slice_of(case, z)
    star, _ = slice_of(case, z, "GT_star")
    minus, _ = slice_of(case, z, scenario)
    sev = severity.loc[(case, scenario)]
    title, blocks = degradation_text(kind, spacing, sev)

    g = grey(crop(ct, centre, half))
    s, m = crop(star, centre, half), crop(minus, centre, half)
    removed, added = s & ~m, m & ~s
    size = 2 * half
    bar = 10 if half >= 40 else 5

    notes = [(f"Yellow box: zoomed area. {UNANNOTATED}", False)] if kind == "omission" else \
            [(f"Yellow box: zoomed area. Each square is one voxel ({spacing[0]:.2f} mm wide).", False)]
    W, side, gap = 10.0, 2.25, 0.12
    left = (W - 4 * side - 3 * gap) / 2
    H = 0.62 + side + 0.42 + caption_height(blocks + notes, W - 2 * left)
    fig = plt.figure(figsize=(W, H))
    y0 = H - 0.62 - side
    fig.text(left / W, (H - 0.12) / H, title, fontweight="bold", fontsize=PT + 2, va="top")
    axs = [fig.add_axes([(left + i * (side + gap)) / W, y0 / H, side / W, side / H]) for i in range(4)]

    overview(axs[0], ct, centre, half)
    axs[0].set_title(f"CT, patient {case[:-7]}, slice {z}", pad=4)
    show(axs[1], paint(g, [(s, MASK)]), f"Clean annotation {GT_STAR}")
    show(axs[2], paint(g, [(m, MASK)]), f"Degraded annotation {GT_MINUS}")
    show(axs[3], paint(g, [(s & m, MASK), (removed, REMOVED), (added, ADDED)]),
         f"Difference {GT_STAR} → {GT_MINUS}")
    for ax in axs[1:]:
        scale_bar(ax, bar, spacing[0], size)

    handles = [Patch(color=MASK, label="artery in the mask"),
               Patch(color=REMOVED, label="removed by the simulated error")]
    if added.any() or kind != "omission":
        handles.append(Patch(color=ADDED, label="added by the simulated error"))
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False,
               bbox_to_anchor=(left / W, (y0 - 0.06) / H), handlelength=1.2, columnspacing=1.5)
    caption(fig, left, y0 - 0.42, W - 2 * left, blocks + notes)
    save(fig, out, f"degradation_{kind}")


def arrow(ax, target, size):
    """Yellow arrow pointing at target (row, col), coming from the emptier side."""
    r, c = target
    dr = -0.22 * size if r > size / 2 else 0.22 * size
    dc = -0.22 * size if c > size / 2 else 0.22 * size
    ax.annotate("", xy=(c, r), xytext=(c + dc, r + dr),
                arrowprops=dict(arrowstyle="-|>", color=ARROW, linewidth=1.8, mutation_scale=12,
                                shrinkA=0, shrinkB=4))


def decimals(values, d):
    """Fewest decimals >= d that keep distinct values distinct once rounded."""
    v = np.asarray(list(values), float)
    while d < 5 and len(np.unique(np.round(v, d))) < len(np.unique(v)):
        d += 1
    return d


def omitted_coverage(case):
    """Share of the omitted voxels (GT* minus GT-, whole 3D scan) that each model predicts."""
    star = load(f"{RAW}/labelsTr/{case}")[0] > 0
    omitted = star & ~(load(f"{RAW}/labelsTr_GT_minus_omission/{case}")[0] > 0)
    fold = case_fold_map()[case]
    return {m: (omitted & (load(f"{RES}/{t}__nnUNetPlans__3d_fullres/fold_{fold}/validation/{case}")[0] > 0)).sum()
            / omitted.sum() for m, (t, _) in MODELS.items()}


def reversal_cases(metrics):
    """(number of cases where M0 is 1st of the three against GT* and last against
    GT_minus_omission on both HD95 and NSD@2mm, number of cases)."""
    ok = None
    for col, low in (("hd95", True), ("nsd", False)):
        r = metrics.pivot_table(index="case", columns=["scenario", "model"], values=col)
        rank = {sc: r[sc].rank(axis=1, ascending=low, method="min")["M0_Star"]
                for sc in ("GT_star", "GT_minus_omission")}
        hit = (rank["GT_star"] == 1) & (rank["GT_minus_omission"] == 3)
        ok = hit if ok is None else ok & hit
    return int(ok.sum()), len(ok)


def rank_text(values, model, lower_is_better):
    v = pd.Series(values)
    rank = v.rank(ascending=lower_is_better, method="min")[model]
    tied = (v == v[model]).sum() > 1
    return int(rank), ("=" if tied else "") + {1: "1st", 2: "2nd", 3: "3rd"}[int(rank)]


def penalty_view():
    """Zoom of VIEW_PENALTY: grey CT, the two references, the three predictions, the omitted
    voxels, and the branch found by M0 alone (largest 2D piece of omitted & M0 & not M1 &
    not M2) with its centre, where the arrows point."""
    case, z, centre, half = VIEW_PENALTY
    ct, spacing = slice_of(case, z)
    refs = {sc: crop(slice_of(case, z, sc)[0], centre, half) for sc in ("GT_star", "GT_minus_omission")}
    preds = {m: crop(slice_of(case, z, model=m)[0], centre, half) for m in MODELS}
    omitted = refs["GT_star"] & ~refs["GT_minus_omission"]
    lab, _ = label(omitted & preds["M0_Star"] & ~preds["M1_Omission"] & ~preds["M2_Drift_mu0"],
                   structure=np.ones((3, 3)))
    piece = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return dict(case=case, z=z, spacing=spacing, size=2 * half, grey=grey(crop(ct, centre, half)),
                refs=refs, preds=preds, omitted=omitted, piece=piece, target=np.argwhere(piece).mean(0))


def case_ranks(metrics, case, scenarios):
    """{(scenario, metric): {model: (rank, text)}} of the three models on one case."""
    case_m = metrics[metrics.case == case].set_index(["scenario", "model"])
    return case_m, {(sc, col): {m: rank_text({k: case_m.loc[(sc, k), col] for k in MODELS}, m, low)
                                for m in MODELS}
                    for sc in scenarios for col, low in (("hd95", True), ("nsd", False))}


def penalty_figure(metrics, out):
    v = penalty_view()
    case, z, spacing, size = v["case"], v["z"], v["spacing"], v["size"]
    g, refs, preds, omitted, target = v["grey"], v["refs"], v["preds"], v["omitted"], v["target"]

    sc_metrics, ranks = case_ranks(metrics, case, refs)
    m0 = {k: v["M0_Star"][0] for k, v in ranks.items()}
    if not (m0[("GT_star", "hd95")] == m0[("GT_star", "nsd")] == 1
            and m0[("GT_minus_omission", "hd95")] == m0[("GT_minus_omission", "nsd")] == 3):
        raise SystemExit(f"[FATAL] {case}: M0 is not 1st against GT* and 3rd against GT- ({m0})")
    cover = omitted_coverage(case)
    n_rev, n_cases = reversal_cases(metrics)
    means = metrics[metrics.scenario.isin(refs)].groupby(["scenario", "model"])[["hd95", "nsd"]].mean()
    for col, low in (("hd95", True), ("nsd", False)):   # the caption says: M0 1st on GT*, last on GT-
        r = means[col].unstack().rank(axis=1, ascending=low)["M0_Star"]
        assert r["GT_star"] == 1 and r["GT_minus_omission"] == 3, (col, r)
    mean = lambda sc, m: means.loc[(sc, m), "hd95"]
    blocks = [
        (f"Same patient ({case[:-7]}, slice {z}), same three predictions: only the reference used "
         f"to score them changes. Scores are computed on the whole 3D scan of this patient, one of "
         f"the {n_rev} of {n_cases} where M0 is 1st against {GT_STAR} and last against {GT_MINUS} on "
         f"both scores.", False),
        ("• Top, clean reference: M0 segments the thin branch at the arrow, which M1 and M2 "
         "largely miss (blue). M0 ranks 1st of 3 on both scores.", False),
        ("• Bottom, degraded reference: the annotation has lost that branch, so the voxels M0 "
         "correctly predicts there now count as errors (orange), as if M0 over-segmented; the "
         "models that missed the branch are no longer penalised. M0 drops to 3rd of 3. Over the "
         f"whole scan, M0 covers {100 * cover['M0_Star']:.0f} % of the erased arteries, M1 "
         f"{100 * cover['M1_Omission']:.0f} % and M2 {100 * cover['M2_Drift_mu0']:.0f} %.", False),
        ("• HD95: 95 % of the voxels of the two masks lie within this distance (mm) of the other "
         "mask; lower is better. NSD@2mm: share of the two outlines lying within 2 mm of each "
         "other; higher is better.", False),
        (f"• All {n_cases} patients, mean HD95 against {GT_STAR}: M0 {mean('GT_star', 'M0_Star'):.2f}, "
         f"M1 {mean('GT_star', 'M1_Omission'):.2f}, M2 {mean('GT_star', 'M2_Drift_mu0'):.2f} mm "
         f"(M0 1st); against {GT_MINUS}: M0 {mean('GT_minus_omission', 'M0_Star'):.2f}, "
         f"M1 {mean('GT_minus_omission', 'M1_Omission'):.2f}, "
         f"M2 {mean('GT_minus_omission', 'M2_Drift_mu0'):.2f} mm (M0 last). NSD@2mm reverses "
         f"the same way. {UNANNOTATED}", False),
    ]

    W, side, gap = 10.0, 2.2, 0.12
    left = (W - 4 * side - 3 * gap) / 2
    head, title_h, score_h = 0.32, 0.25, 0.5
    row_h = head + title_h + side + score_h
    H = 0.55 + 2 * row_h + 0.38 + caption_height(blocks, W - 2 * left)
    fig = plt.figure(figsize=(W, H))
    fig.text(left / W, (H - 0.12) / H, "Same predictions, two references: M0 drops from 1st to last",
             fontweight="bold", fontsize=PT + 2, va="top")
    rows = [("GT_star", f"Scored against the clean annotation {GT_STAR}"),
            ("GT_minus_omission", f"Scored against the degraded annotation {GT_MINUS} "
                                  f"(thin branches omitted)")]
    for i, (sc, header) in enumerate(rows):
        top = H - 0.55 - i * row_h
        fig.text(left / W, (top - 0.05) / H, header, fontweight="bold", va="top", color="#333333")
        y0 = top - head - title_h - side
        ax = fig.add_axes([left / W, y0 / H, side / W, side / H])
        show(ax, paint(g, [(refs[sc], MASK)]), f"Reference {GT_STAR if i == 0 else GT_MINUS}")
        if i == 1:
            ax.contour(omitted.astype(float), [0.5], colors=REMOVED, linewidths=1.0,
                       linestyles=[(0, (2, 1.5))])
        scale_bar(ax, 10, spacing[0], size)
        for j, m in enumerate(MODELS):
            ax = fig.add_axes([(left + (j + 1) * (side + gap)) / W, y0 / H, side / W, side / H])
            p, ref = preds[m], refs[sc]
            show(ax, paint(g, [(p & ref, MASK), (p & ~ref, REMOVED), (ref & ~p, ADDED)]), MODELS[m][1])
            arrow(ax, target, size)
            hd = sc_metrics.loc[(sc, m), "hd95"]
            nsd = sc_metrics.loc[(sc, m), "nsd"]
            d_hd = decimals(sc_metrics.loc[[(sc, k) for k in MODELS], "hd95"], 2)
            d_nsd = decimals(sc_metrics.loc[[(sc, k) for k in MODELS], "nsd"], 3)
            fig.text((left + (j + 1) * (side + gap) + side / 2) / W, (y0 - 0.07) / H,
                     f"HD95 {hd:.{d_hd}f} mm ({ranks[(sc, 'hd95')][m][1]})\n"
                     f"NSD@2mm {nsd:.{d_nsd}f} ({ranks[(sc, 'nsd')][m][1]})",
                     ha="center", va="top", linespacing=1.3,
                     fontweight="bold" if m == "M0_Star" else "normal")

    y_leg = H - 0.55 - 2 * row_h
    fig.legend(handles=[Patch(color=MASK, label="prediction matches the reference"),
                        Patch(color=REMOVED, label="predicted, not in the reference (error)"),
                        Patch(color=ADDED, label="in the reference, missed (error)"),
                        plt.Line2D([], [], color=REMOVED, linestyle=(0, (2, 1.5)),
                                   label=f"erased in {GT_MINUS}")],
               loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(left / W, y_leg / H),
               handlelength=1.4, columnspacing=1.2)

    caption(fig, left, y_leg - 0.38, W - 2 * left, blocks)
    cov = {m: (preds[m] & v["piece"]).sum() for m in MODELS}
    print(f"[{case} z={z}] arrow at {target.round(1)}, pixels of that piece covered: {cov}")
    save(fig, out, "penalty_omission")


def simple_figure(metrics, out, overlay=True, bare=False):
    """omission_simple; overlay False draws the M0 prediction alone in the third panel, not
    coloured against GT- (omission_simple_m0); bare drops the title and the caption."""
    case, z, centre, half = VIEW_OMISSION
    ct, spacing = slice_of(case, z)
    g = grey(crop(ct, centre, half))
    star = crop(slice_of(case, z, "GT_star")[0], centre, half)
    minus = crop(slice_of(case, z, "GT_minus_omission")[0], centre, half)
    m0 = crop(slice_of(case, z, model="M0_Star")[0], centre, half)
    case_m, ranks = case_ranks(metrics, case, ("GT_star", "GT_minus_omission"))
    for col in ("hd95", "nsd"):   # the caption says: M0 1st against GT*, 3rd against GT-
        assert ranks[("GT_star", col)]["M0_Star"][0] == 1, col
        assert ranks[("GT_minus_omission", col)]["M0_Star"][0] == 3, col
    score = lambda sc, col: case_m.loc[(sc, "M0_Star"), col]
    orange = m0 & ~minus
    share = 100 * (orange & star).sum() / orange.sum()
    blocks = [
        (f"• Orange: {share:.0f} % of it is arteries of the clean annotation that {GT_MINUS} omitted "
         f"(the rest: M0 slightly wider than {GT_STAR} at the edges). M0 segments them, which is "
         f"correct, but scored against {GT_MINUS} they count as errors.", False) if overlay else
        (f"• M0 segments the thin branches that {GT_MINUS} omitted: {share:.0f} % of what M0 predicts "
         f"outside {GT_MINUS} is arteries of the clean annotation (the rest: M0 slightly wider than "
         f"{GT_STAR} at the edges). This is correct, but scored against {GT_MINUS} these voxels count "
         f"as errors.", False),
        (f"• M0 on the whole 3D scan of this patient: HD95 {score('GT_star', 'hd95'):.2f} mm against "
         f"{GT_STAR} (1st of 3 models), {score('GT_minus_omission', 'hd95'):.2f} mm against {GT_MINUS} "
         f"(3rd of 3); NSD@2mm {score('GT_star', 'nsd'):.3f} (1st), then "
         f"{score('GT_minus_omission', 'nsd'):.3f} (3rd).", False),
    ]

    W, side, gap, left = 7.6, 2.4, 0.1, 0.1
    top = 0.32 if bare else 0.62
    H = top + side + (0.44 if bare else 0.42 + caption_height(blocks, W - 2 * left))
    fig = plt.figure(figsize=(W, H))
    y0 = H - top - side
    if not bare:
        fig.text(left / W, (H - 0.12) / H, f"M0 segments the branches {GT_MINUS} omitted, and is "
                 "penalised for it", fontweight="bold", fontsize=PT + 2, va="top")
    axs = [fig.add_axes([(left + i * (side + gap)) / W, y0 / H, side / W, side / H]) for i in range(3)]
    show(axs[0], paint(g, [(star, MASK)]), f"{GT_STAR}: clean annotation")
    show(axs[1], paint(g, [(minus, MASK)]), f"{GT_MINUS}: thin branches omitted")
    if overlay:
        show(axs[2], paint(g, [(m0 & minus, MASK), (m0 & ~minus, REMOVED), (minus & ~m0, ADDED)]),
             f"M0 prediction over {GT_MINUS}")
        handles = [Patch(color=MASK, label=f"M0 and {GT_MINUS} agree"),
                   Patch(color=REMOVED, label=f"M0 only (error against {GT_MINUS})"),
                   Patch(color=ADDED, label=f"{GT_MINUS} only")]
    else:
        show(axs[2], paint(g, [(m0, MASK)]), "M0 prediction")
        handles = [Patch(color=MASK, label="artery in the annotation or in the prediction")]
    for ax in axs:
        scale_bar(ax, 10, spacing[0], 2 * half)
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False,
               bbox_to_anchor=(left / W, (y0 - 0.06) / H), handlelength=1.2, columnspacing=1.2)
    if bare:
        fig.text((W - left) / W, (y0 - 0.1) / H, f"{case[:-7]}, slice {z}", ha="right", va="top",
                 color="#555555", fontsize=PT - 1)
    else:
        caption(fig, left, y0 - 0.42, W - 2 * left, blocks)
        fig.text((W - left) / W, (y0 + side + 0.3) / H, f"{case[:-7]}, slice {z}", ha="right",
                 va="bottom", color="#555555", fontsize=PT - 1)
    save(fig, out, "omission_simple" if overlay else "omission_simple_m0")


def gap_figure(metrics, out, bare=False):
    """A branch the annotation lacks: M0 finds it and is scored lower than M1 and M2; bare
    drops the scores under the panels."""
    case, z, centre, half = VIEW_GAP
    ct, spacing = slice_of(case, z)
    g = grey(crop(ct, centre, half))
    star = crop(slice_of(case, z, "GT_star")[0], centre, half)
    preds = {m: crop(slice_of(case, z, model=m)[0], centre, half) for m in MODELS}
    # the branch: largest 2D piece segmented by M0 alone, outside GT*
    lab, _ = label(preds["M0_Star"] & ~star & ~preds["M1_Omission"] & ~preds["M2_Drift_mu0"],
                   structure=np.ones((3, 3)))
    target = np.argwhere(lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1).mean(0)
    refs = ("GT_star", "GT_minus_omission")
    case_m, ranks = case_ranks(metrics, case, refs)
    for sc in refs:   # the ranks shown: M0 below M1 and M2 against both references
        for col in ("hd95", "nsd"):
            assert ranks[(sc, col)]["M0_Star"][0] == 3, (sc, col)

    W, side, gap, left = 10.2, 1.92, 0.1, 0.1
    score_h = 0.1 if bare else 0.82
    H = 0.35 + side + score_h + 0.28 + 0.03 * (plt.rcParams["font.size"] - PT)   # room for a larger legend
    fig = plt.figure(figsize=(W, H))
    y0 = H - 0.35 - side
    axs = [fig.add_axes([(left + i * (side + gap)) / W, y0 / H, side / W, side / H]) for i in range(5)]
    show(axs[0], paint(g, []), "CT")
    show(axs[1], paint(g, [(star, MASK)]), f"Annotation {GT_STAR}")
    short = {"M0_Star": "M0", "M1_Omission": "M1", "M2_Drift_mu0": "M2"}
    for ax, m in zip(axs[2:], MODELS):
        p = preds[m]
        show(ax, paint(g, [(p & star, MASK), (p & ~star, REMOVED), (star & ~p, ADDED)]),
             f"{short[m]} vs. {GT_STAR}")
        if bare:
            continue
        x = ax.get_position().x0 * W + side / 2
        lines = []
        for sc in refs:
            d_nsd = decimals(case_m.loc[[(sc, k) for k in MODELS], "nsd"], 3)
            lines.append(f"vs {'GT*' if sc == 'GT_star' else GT_MINUS}: HD95 {case_m.loc[(sc, m), 'hd95']:.2f} mm "
                         f"({ranks[(sc, 'hd95')][m][1]})\nNSD {case_m.loc[(sc, m), 'nsd']:.{d_nsd}f} "
                         f"({ranks[(sc, 'nsd')][m][1]})")
        fig.text(x / W, (y0 - 0.07) / H, "\n".join(lines), ha="center", va="top", linespacing=1.3,
                 fontsize=PT - 1, fontweight="bold" if m == "M0_Star" else "normal")
    for ax in axs:
        arrow(ax, target, 2 * half)
    scale_bar(axs[0], 10, spacing[0], 2 * half)
    fig.legend(handles=[Patch(color=MASK, label="matches the annotation"),
                        Patch(color=REMOVED, label="segmented, not in the annotation (error)"),
                        Patch(color=ADDED, label="in the annotation, missed (error)")],
               loc="upper left", ncol=3, frameon=False,
               bbox_to_anchor=(left / W, (y0 - score_h) / H), handlelength=1.2, columnspacing=1.5)
    save(fig, out, "annotation_gap")


def outline(ax, mask, colour, width=0.9):
    if mask.any():
        ax.contour(mask.astype(float), [0.5], colors=colour, linewidths=width)


def gap_context_figure(out):
    case, z, centre, half = VIEW_GAP
    level, width = -600, 1500   # standard lung window: shows the bronchial walls
    ct, spacing = load(f"{RAW}/imagesTr/{case.replace('.nii.gz', '_0000.nii.gz')}")
    ct = ct.astype(np.float32)
    star = load(f"{RAW}/labelsTr/{case}")[0] > 0
    fold = case_fold_map()[case]
    preds = {m: load(f"{RES}/{t}__nnUNetPlans__3d_fullres/fold_{fold}/validation/{case}")[0] > 0
             for m, (t, _) in MODELS.items()}
    # the branch of annotation_gap in 3D: the 26-connected piece of M0 & not GT* & not M1 &
    # not M2 that covers most of the 2D branch on the slice shown there
    lab, _ = label(preds["M0_Star"] & ~star & ~preds["M1_Omission"] & ~preds["M2_Drift_mu0"],
                   structure=np.ones((3, 3, 3)))
    on_slice = crop(axial(lab, z), centre, half)
    ids, counts = np.unique(on_slice[on_slice > 0], return_counts=True)
    branch = lab == ids[np.argmax(counts)]
    zs = np.nonzero(branch.any((0, 1)))[0]
    xc, yc, zc = np.round(np.argwhere(branch).mean(0)).astype(int)
    slices = list(range(zs.min() - 3, zs.min() + 9))

    W, side, gap, left = 10.2, 1.6, 0.08, 0.1
    t = 0.24
    mip_w, mip_gap = 4.95, 0.1
    hx, hz, slab = 70, 30, 3   # reformats: +/- 70 voxels in plane, +/- 30 slices, slab of 7 voxels
    aspect = spacing[2] / spacing[0]
    mip_h = mip_w * (2 * hz) * aspect / (2 * hx)
    H = 0.1 + 2 * (t + side) + 0.12 + t + mip_h + 0.75
    fig = plt.figure(figsize=(W, H))

    for i, k in enumerate(slices):
        r, c = divmod(i, 6)
        y0 = H - 0.1 - (r + 1) * (t + side)
        ax = fig.add_axes([(left + c * (side + gap)) / W, y0 / H, side / W, side / H])
        ax.imshow(grey(crop(axial(ct, k), centre, half), level, width), cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        outline(ax, crop(axial(star, k), centre, half), MASK)
        outline(ax, crop(axial(branch, k), centre, half), REMOVED, 1.1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"slice {k}" + (" (figure)" if k == z else ""), pad=3, fontsize=PT - 1,
                     fontweight="bold" if k == z else "normal")
    scale_bar(fig.axes[0], 10, spacing[0], 2 * half)

    y_mip = H - 0.1 - 2 * (t + side) - 0.12 - t - mip_h
    x0, x1 = max(xc - hx, 0), min(xc + hx, ct.shape[0])
    y0_, y1_ = max(yc - hx, 0), min(yc + hx, ct.shape[1])
    z0, z1 = max(zc - hz, 0), min(zc + hz, ct.shape[2])
    views = {   # MIP slab, displayed with superior at the top
        "Coronal MIP, 4 mm (R left)": lambda v: v[x0:x1, yc - slab:yc + slab + 1, z0:z1].max(1)[::-1, ::-1].T,
        "Sagittal MIP, 4 mm (anterior left)": lambda v: v[xc - slab:xc + slab + 1, y0_:y1_, z0:z1].max(0)[::-1, ::-1].T,
    }
    for j, (title, proj) in enumerate(views.items()):
        ax = fig.add_axes([(left + j * (mip_w + mip_gap)) / W, y_mip / H, mip_w / W, mip_h / H])
        ax.imshow(grey(proj(ct), level, width), cmap="gray", vmin=0, vmax=1, aspect=aspect,
                  interpolation="nearest")
        outline(ax, proj(star), MASK)
        outline(ax, proj(branch), REMOVED, 1.1)
        ax.axhline(z1 - 1 - z, color=ARROW, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, pad=3, fontsize=PT - 1)

    fig.legend(handles=[plt.Line2D([], [], color=MASK, label=f"annotation {GT_STAR}"),
                        plt.Line2D([], [], color=REMOVED, label="branch segmented by M0 only"),
                        plt.Line2D([], [], color=ARROW, linestyle=(0, (4, 3)),
                                   label=f"slice {z}, the one of annotation_gap")],
               loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(left / W, (y_mip - 0.05) / H),
               handlelength=1.8, columnspacing=1.5)
    fig.text(left / W, (y_mip - 0.42) / H,
             f"{case[:-7]}. Lung window W {width} / L {str(level).replace('-', '−')} HU. Top: axial slices 1 mm apart (zoom of "
             f"annotation_gap). Bottom: maximum-intensity projections over 7 voxels through the branch.",
             va="top", fontsize=PT - 1, color="#333333")
    print(f"[{case}] branch: {branch.sum()} voxels, slices {zs.min()}-{zs.max()}, centre (x, y, z) = {xc, yc, zc}")
    save(fig, out, "annotation_gap_context")


def reversal_figure(metrics, results_dir, out):
    v = penalty_view()
    case, z, spacing, size = v["case"], v["z"], v["spacing"], v["size"]
    g, refs, preds, omitted, target = v["grey"], v["refs"], v["preds"], v["omitted"], v["target"]
    shown = {"M0_Star": "M0: trained on clean labels", "M2_Drift_mu0": "M2: never saw omission noise"}
    rows = {"GT_star": f"Scored against the clean annotation {GT_STAR}",
            "GT_minus_omission": f"Scored against {GT_MINUS}: thin branches omitted"}
    case_m, ranks = case_ranks(metrics, case, rows)

    rank_mean = pd.read_csv(os.path.join(results_dir, "rank_matrix.csv")).set_index(["metric", "scenario"])
    tests = pd.read_csv(os.path.join(results_dir, "rank_reversal_tests.csv"))
    rev = tests[(tests.model_a == "M0_Star") & (tests.scenario_2 == "GT_minus_omission")
                & tests.metric.isin(["hd95", "nsd"])]
    # what the figure says: M0 1st -> 3rd on both scores, all four reversals significant
    for col in ("hd95", "nsd"):
        assert rank_mean.loc[(col, "GT_star"), "rank_M0_Star"] == 1, col
        assert rank_mean.loc[(col, "GT_minus_omission"), "rank_M0_Star"] == 3, col
        for sc in rows:
            assert ranks[(sc, col)]["M0_Star"][0] == (1 if sc == "GT_star" else 3), (sc, col)
    assert len(rev) == 4 and rev.is_reversal.all()
    pairs = pd.read_csv(os.path.join(results_dir, "inter_model_by_reference.csv"))
    m1_m2 = pairs[(pairs.model_a == "M1_Omission") & (pairs.model_b == "M2_Drift_mu0")
                  & pairs.metric.isin(["hd95", "nsd"]) & pairs.scenario.isin(rows)]
    assert len(m1_m2) == 4 and (m1_m2.p_fdr > 0.05).all()   # the caption says: M1 ~ M2
    p_exp = int(np.ceil(np.log10(rev.p_fdr.max())))
    means = metrics.groupby(["scenario", "model"])[["hd95", "nsd"]].mean()
    n_cases = metrics.case.nunique()

    blocks = [
        (f"• Left, patient {case[:-7]}, slice {z} (scores of the whole 3D scan): the degraded "
         f"reference has lost thin branches (dashed outline). M0 segments the branch at the arrow: "
         f"correct against {GT_STAR}, an error against {GT_MINUS} (orange). M2 largely misses it "
         f"(blue), so it is penalised against {GT_STAR} only.", False),
        (f"• Right, all {n_cases} patients (rank of the mean score): the same reversal. M1, "
         f"trained with omission noise, behaves like M2 (the two never differ significantly). All "
         f"four reversals (M0 vs M1, M0 vs M2, on both scores) are significant after FDR correction "
         f"(paired Wilcoxon interaction tests; p under the chart).", False),
        ("• HD95: 95 % of the voxels of the two masks lie within this distance (mm) of the other "
         "mask; lower is better. NSD@2mm: share of the two outlines within 2 mm of each other; "
         f"higher is better. {UNANNOTATED}", False),
    ]

    W, side, gap, left = 10.2, 2.0, 0.1, 0.3
    head, title_h, score_h = 0.3, 0.24, 0.45
    row_h = head + title_h + side + score_h
    top0 = 0.55
    H = top0 + 2 * row_h + 0.45 + caption_height(blocks, W - 2 * left)
    fig = plt.figure(figsize=(W, H))
    fig.text(left / W, (H - 0.12) / H, "When the reference omits thin branches, the best model "
             "ranks last", fontweight="bold", fontsize=PT + 3, va="top")

    centres = {}
    for i, (sc, header) in enumerate(rows.items()):
        top = H - top0 - i * row_h
        fig.text(left / W, (top - 0.05) / H, header, fontweight="bold", va="top", color="#333333")
        y0 = top - head - title_h - side
        centres[sc] = y0 + side / 2
        ax = fig.add_axes([left / W, y0 / H, side / W, side / H])
        show(ax, paint(g, [(refs[sc], MASK)]), f"Reference {GT_STAR if i == 0 else GT_MINUS}")
        if i == 1:
            ax.contour(omitted.astype(float), [0.5], colors=REMOVED, linewidths=1.0,
                       linestyles=[(0, (2, 1.5))])
        scale_bar(ax, 10, spacing[0], size)
        for j, (m, title) in enumerate(shown.items()):
            x = left + (j + 1) * (side + gap)
            ax = fig.add_axes([x / W, y0 / H, side / W, side / H])
            p, ref = preds[m], refs[sc]
            show(ax, paint(g, [(p & ref, MASK), (p & ~ref, REMOVED), (ref & ~p, ADDED)]), title)
            arrow(ax, target, size)
            d_nsd = decimals(case_m.loc[[(sc, k) for k in MODELS], "nsd"], 3)
            fig.text((x + side / 2) / W, (y0 - 0.07) / H,
                     f"HD95 {case_m.loc[(sc, m), 'hd95']:.2f} mm, {ranks[(sc, 'hd95')][m][1]} of 3\n"
                     f"NSD@2mm {case_m.loc[(sc, m), 'nsd']:.{d_nsd}f}, {ranks[(sc, 'nsd')][m][1]} of 3",
                     ha="center", va="top", linespacing=1.3,
                     fontweight="bold" if m == "M0_Star" else "normal")

    # rank of the three models over all cases: GT* on the top row, GT- on the bottom row
    x_chart, w_chart, gap_chart = left + 3 * side + 2 * gap + 0.55, 1.3, 0.3
    top = H - top0
    fig.text(x_chart / W, (top - 0.05) / H, f"All {n_cases} patients: rank of the 3 models",
             fontweight="bold", va="top", color="#333333")
    c1, c0 = centres["GT_star"], centres["GT_minus_omission"]
    pad = 0.55
    names = {"M0_Star": "M0", "M1_Omission": "M1", "M2_Drift_mu0": "M2"}
    for k, (col, label_, unit) in enumerate((("hd95", "HD95", " mm"), ("nsd", "NSD@2mm", ""))):
        ax = fig.add_axes([(x_chart + k * (w_chart + gap_chart)) / W, (c0 - pad) / H,
                           w_chart / W, (c1 - c0 + 2 * pad) / H])
        ax.set_xlim(0.5, 3.5)
        ax.set_ylim(-pad / (c1 - c0), 1 + pad / (c1 - c0))
        for y in (0, 1):
            ax.axhline(y, color="#dddddd", linewidth=0.8, zorder=0)
        for m in MODELS:
            r = [rank_mean.loc[(col, sc), f"rank_{m}"] for sc in rows]
            em = m == "M0_Star"
            ax.plot(r, [1, 0], "-o", color="black" if em else "#9a9a9a", linewidth=2.6 if em else 1.3,
                    markersize=7 if em else 5, zorder=3 if em else 2)
            for y, rr, sc, va, dy in ((1, r[0], "GT_star", "bottom", 0.06), (0, r[1], "GT_minus_omission", "top", -0.06)):
                d = 2 if col == "hd95" else 3   # M1 and M2 tie at this precision: no significant gap
                ax.text(rr, y + dy, f"{names[m]}\n{means.loc[(sc, m), col]:.{d}f}" if va == "bottom"
                        else f"{means.loc[(sc, m), col]:.{d}f}\n{names[m]}", ha="center", va=va,
                        fontsize=PT - 1, fontweight="bold" if em else "normal",
                        color="black" if em else "#555555", linespacing=1.1)
        ax.set_xticks([1, 2, 3], ["1st", "2nd", "3rd"])
        ax.tick_params(length=0, labelsize=PT - 1, labelcolor="#555555")
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{label_}{unit}\n{'lower' if col == 'hd95' else 'higher'} is better",
                     fontsize=PT - 1, pad=18)

    fig.text((x_chart + w_chart + gap_chart / 2) / W, (c0 - pad - 0.42) / H,
             f"M0 1st → 3rd: p < 10$^{{{p_exp}}}$ (FDR)", ha="center", va="top", color="#333333")

    y_leg = H - top0 - 2 * row_h
    fig.legend(handles=[Patch(color=MASK, label="matches the reference"),
                        Patch(color=REMOVED, label="predicted, not in the reference (error)"),
                        Patch(color=ADDED, label="in the reference, missed (error)"),
                        plt.Line2D([], [], color=REMOVED, linestyle=(0, (2, 1.5)),
                                   label=f"erased in {GT_MINUS}")],
               loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(left / W, y_leg / H),
               handlelength=1.4, columnspacing=1.2)
    caption(fig, left, y_leg - 0.4, W - 2 * left, blocks)
    save(fig, out, "omission_reversal")


def misalignment_figure(metrics, out):
    case, z, centre, half = VIEW_MISALIGN
    ct, spacing = slice_of(case, z)
    g = grey(crop(ct, centre, half))
    m0 = crop(slice_of(case, z, model="M0_Star")[0], centre, half)
    scenarios = {"GT_star": f"M0 vs. clean {GT_STAR}",
                 "GT_minus_drift_neg": f"M0 vs. {GT_MINUS} too tight (μ = −0.5)",
                 "GT_minus_drift_pos": f"M0 vs. {GT_MINUS} too loose (μ = +0.5)"}
    refs = {sc: crop(slice_of(case, z, sc)[0], centre, half) for sc in scenarios}
    size = 2 * half

    case_m = metrics[metrics.case == case].set_index(["scenario", "model"])
    means = metrics[metrics.scenario.isin(scenarios)].groupby(["scenario", "model"])[["nsd05", "volume_delta"]].mean()
    for sc in scenarios:   # the caption says: M0 stays 1st on NSD@0.5mm with every reference
        assert means.loc[sc, "nsd05"].idxmax() == "M0_Star", sc
    drop = {m: means.loc[("GT_star", m), "nsd05"] - means.loc[[("GT_minus_drift_neg", m), ("GT_minus_drift_pos", m)], "nsd05"].mean()
            for m in MODELS}
    pct = lambda v: f"{100 * v:+.0f}".replace("-", "−")
    n_cases = metrics.case.nunique()
    mean_m0 = lambda sc, col: means.loc[(sc, "M0_Star"), col]
    blocks = [
        ("• The M0 prediction is the same in the three panels; only the reference changes. M0 "
         "follows the clean outline closely. Against the tight outline, the rim M0 correctly "
         "includes counts as extra (orange): M0 seems to over-segment. Against the loose outline, "
         "the rim the reference added counts as missed (blue): M0 seems to under-segment.", False),
        (f"• All {n_cases} patients, mean for M0: NSD@0.5mm {mean_m0('GT_star', 'nsd05'):.2f} against "
         f"{GT_STAR}, {mean_m0('GT_minus_drift_neg', 'nsd05'):.2f} and "
         f"{mean_m0('GT_minus_drift_pos', 'nsd05'):.2f} against the tight and loose outlines; volume "
         f"{pct(mean_m0('GT_star', 'volume_delta'))} %, {pct(mean_m0('GT_minus_drift_neg', 'volume_delta'))} % "
         f"and {pct(mean_m0('GT_minus_drift_pos', 'volume_delta'))} %. M1 and M2 lose about as much "
         f"NSD@0.5mm (M0 {drop['M0_Star']:.3f}, M1 {drop['M1_Omission']:.3f}, M2 "
         f"{drop['M2_Drift_mu0']:.3f} on average), so with these references M0 stays 1st: a "
         f"shifted outline costs every model alike. Only the omission reference reverses the "
         f"ranking.", False),
        ("• NSD@0.5mm: share of the two outlines lying within 0.5 mm of each other; higher is "
         f"better. Volume: (prediction − reference) / reference. Each square is one voxel "
         f"({spacing[0]:.2f} mm wide).", False),
    ]

    W, side, gap = 10.0, 2.25, 0.12
    left = (W - 4 * side - 3 * gap) / 2
    score_h = 0.5
    H = 0.62 + side + score_h + 0.42 + caption_height(blocks, W - 2 * left)
    fig = plt.figure(figsize=(W, H))
    y0 = H - 0.62 - side
    fig.text(left / W, (H - 0.12) / H, "Same M0 prediction, three references: a shifted outline "
             "makes a correct boundary look wrong", fontweight="bold", fontsize=PT + 2, va="top")
    axs = [fig.add_axes([(left + i * (side + gap)) / W, y0 / H, side / W, side / H]) for i in range(4)]
    show(axs[0], paint(g, [(m0, MASK)]), f"M0 prediction, {case[:-7]}, slice {z}")
    scale_bar(axs[0], 5, spacing[0], size)
    for ax, (sc, title) in zip(axs[1:], scenarios.items()):
        ref = refs[sc]
        show(ax, paint(g, [(m0 & ref, MASK), (m0 & ~ref, REMOVED), (ref & ~m0, ADDED)]), title)
        x = ax.get_position().x0 * W + side / 2
        fig.text(x / W, (y0 - 0.07) / H,
                 f"NSD@0.5mm {case_m.loc[(sc, 'M0_Star'), 'nsd05']:.2f}\n"
                 f"volume {pct(case_m.loc[(sc, 'M0_Star'), 'volume_delta'])} %",
                 ha="center", va="top", linespacing=1.3)
    fig.text((left + side / 2) / W, (y0 - 0.07) / H, "whole 3D scan:", ha="center", va="top",
             color="#555555")
    y_leg = y0 - score_h
    fig.legend(handles=[Patch(color=MASK, label="M0 matches the reference"),
                        Patch(color=REMOVED, label="M0 has it, the reference does not"),
                        Patch(color=ADDED, label="the reference has it, M0 does not")],
               loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(left / W, y_leg / H),
               handlelength=1.2, columnspacing=1.5)
    caption(fig, left, y_leg - 0.38, W - 2 * left, blocks)
    print(f"[{case} z={z}] M0 vs references in the zoom: "
          + ", ".join(f"{sc} extra {(m0 & ~r).sum()} missed {(r & ~m0).sum()}" for sc, r in refs.items()))
    save(fig, out, "misalignment_drift")


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[OK] {os.path.join(out, name)}.png/.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out", default=None, help="output directory (default: <results_dir>/figures/slices)")
    ap.add_argument("--ref", default="GT", help="symbol of the references in the labels (GT or R)")
    ap.add_argument("--font", type=float, default=PT, help="base font size (pt) before any scaling")
    ap.add_argument("--only_gap", action="store_true",
                    help="write only no_text/annotation_gap (the paper's version)")
    args = ap.parse_args()

    global GT_STAR, GT_MINUS
    GT_STAR, GT_MINUS = f"{args.ref}*", rf"{args.ref}$^{{-}}$"
    plt.rcParams.update({"font.size": args.font, "axes.titlesize": args.font,
                         "legend.fontsize": args.font - 1})

    out = args.out or os.path.join(args.results_dir, "figures", "slices")
    os.makedirs(out, exist_ok=True)
    metrics = pd.read_csv(os.path.join(args.results_dir, "metrics.csv"))
    metrics = metrics[metrics.model.isin(MODELS) & (metrics.eval_kind == "oof")]
    if args.only_gap:
        os.makedirs(os.path.join(out, "no_text"), exist_ok=True)
        gap_figure(metrics, os.path.join(out, "no_text"), bare=True)
        return
    severity = pd.read_csv(os.path.join(args.results_dir, "reference_severity.csv")).set_index(["case", "scenario"])

    for kind, scenario, view in (("omission", "GT_minus_omission", VIEW_OMISSION),
                                 ("drift_neg", "GT_minus_drift_neg", VIEW_DRIFT),
                                 ("drift_pos", "GT_minus_drift_pos", VIEW_DRIFT)):
        degradation_figure(kind, scenario, view, severity, out)
    penalty_figure(metrics, out)
    os.makedirs(os.path.join(out, "no_text"), exist_ok=True)
    for overlay in (True, False):
        simple_figure(metrics, out, overlay)
        simple_figure(metrics, os.path.join(out, "no_text"), overlay, bare=True)
    gap_figure(metrics, out)
    gap_figure(metrics, os.path.join(out, "no_text"), bare=True)
    gap_context_figure(out)
    reversal_figure(metrics, args.results_dir, out)
    misalignment_figure(metrics, out)


if __name__ == "__main__":
    main()
