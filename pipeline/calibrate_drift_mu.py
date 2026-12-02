#!/usr/bin/env python3
"""What does the bias mu of the boundary drift do to the labels? (no training, CPU)

The dose trainers (nnUNetTrainerDoseDriftMu*) train on boundary_drift r1 p0.5 with a bias
mu. Before spending GPU time, this measures on the 85 references R* what each mu does to
a label: volume change, Dice and NSD@0.5 mm against R*. It answers:
  - is mu = 0 neutral? (measured on 6 cases in 2026-11: no, about +1 % volume);
  - where does the effect saturate? (the drift only moves the +/- 1 voxel surface band);
  - which mu give evenly spaced volume changes -> the grid of the dose campaign.

    python pipeline/calibrate_drift_mu.py --workers 8            # all cases, 2 draws
    python pipeline/calibrate_drift_mu.py --limit 5 --workers 2  # trial

Outputs: results/drift_mu_calibration.csv (case x mu x draw),
         results/drift_mu_calibration_summary.csv (mean, sd per mu).
"""
import argparse
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MUS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
R, P = 1, 0.5            # as in the M2 / dose trainers
DRAWS = (1, 2)


def one_case(path):
    import nibabel as nib
    from prgt.metrics import compute_nsd
    from prgt.noise import apply_noise
    img = nib.load(path)
    gt = np.asarray(img.dataobj) > 0
    sp = tuple(float(s) for s in img.header.get_zooms()[:3])
    v0 = int(gt.sum())
    rows = []
    for mu in MUS:
        for seed in DRAWS:
            n = apply_noise(gt.astype(np.uint8), "boundary_drift", R, P, seed, sp, 4.0, mu) > 0
            vn = int(n.sum())
            rows.append(dict(case=os.path.basename(path), mu=mu, draw=seed,
                             volume_change=(vn - v0) / v0,
                             dice=2 * int((n & gt).sum()) / (vn + v0),
                             nsd05=compute_nsd(n, gt, sp, 0.5)))
    print(os.path.basename(path), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    ap.add_argument("--labels", default=os.path.join(raw, "Dataset100_PARSE", "labelsTr"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/drift_mu_calibration.csv")
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(args.labels, "*.nii.gz")))
    if args.limit:
        paths = paths[:: max(len(paths) // args.limit, 1)][:args.limit]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for res in ex.map(one_case, paths) for r in res]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import pandas as pd
    s = pd.DataFrame(rows).groupby("mu")[["volume_change", "dice", "nsd05"]].agg(["mean", "std"])
    s.columns = ["_".join(c) for c in s.columns]
    s.round(4).to_csv(args.out.replace(".csv", "_summary.csv"))
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
