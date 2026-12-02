#!/usr/bin/env python3
"""Inventory of every nnU-Net training: what noise each fold REALLY trained on.

Why: until 2026-11-24 the configuration silently overrode the noise of the dedicated
trainers, so the "M2" models (nnUNetTrainerDriftMu0*) trained on distal_omission. The
trainer's name said nothing reliable; only debug.json (written by nnU-Net at run time,
it dumps the trainer attributes) and noise_manifest.json (written by our trainers since
2026-12) do. Run this after every campaign, BEFORE any analysis.

    python cluster/audit_runs.py                      # $nnUNet_results or nnUNet_data/nnUNet_results
    python cluster/audit_runs.py --root /path/to/nnUNet_results --out results/run_manifest.csv

Columns: dataset, trainer, fold, state (final / in_progress / empty), noise (from
noise_manifest.json, else debug.json), observed volume change (manifest only), epochs,
host, and `flag` when the noise contradicts what the trainer name announces.
"""
import argparse
import csv
import json
import os
import re
import sys

# what a trainer name announces (prefix match, longest first); None = no label noise
EXPECTED = [
    ("nnUNetTrainerDriftMu0Fixed", "boundary_drift"),
    ("nnUNetTrainerDriftMu0", "distal_omission"),   # legacy: known to be omission (the bug)
    ("nnUNetTrainerDegradedOmissionOnly", "distal_omission"),
    ("nnUNetTrainerStd", None),
    ("nnUNetTrainer__", None),
]


def expected_family(trainer: str):
    for prefix, fam in EXPECTED:
        if trainer == prefix.rstrip("_") or trainer.startswith(prefix.rstrip("_") + "_") \
                or trainer == prefix:
            return fam
    return "?"


def noise_of(fold_dir: str):
    """(noise string, observed volume change or '', source)."""
    man = os.path.join(fold_dir, "noise_manifest.json")
    if os.path.exists(man):
        m = json.load(open(man))
        obs = m.get("observed", {})
        vc = obs.get("volume_change") if obs.get("batches") else ""
        return json.dumps(m.get("pipeline")), vc, "manifest"
    dbg = os.path.join(fold_dir, "debug.json")
    if os.path.exists(dbg):
        d = json.load(open(dbg))
        return str(d.get("degradation_pipeline", "none")), "", "debug.json"
    return "", "", "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("nnUNet_results", "nnUNet_data/nnUNet_results"))
    ap.add_argument("--out", default="results/run_manifest.csv")
    args = ap.parse_args()
    rows = []
    for ds in sorted(os.listdir(args.root)):
        dsdir = os.path.join(args.root, ds)
        if not os.path.isdir(dsdir):
            continue
        for tdir in sorted(os.listdir(dsdir)):
            if "__" not in tdir:
                continue
            trainer = tdir.split("__")[0]
            for fold in sorted(os.listdir(os.path.join(dsdir, tdir))):
                fdir = os.path.join(dsdir, tdir, fold)
                if not (os.path.isdir(fdir) and fold.startswith("fold_")):
                    continue
                files = os.listdir(fdir)
                state = ("final" if "checkpoint_final.pth" in files else
                         "in_progress" if "checkpoint_latest.pth" in files else "empty")
                noise, vc, src = noise_of(fdir)
                epochs, host = "", ""
                if "debug.json" in files:
                    d = json.load(open(os.path.join(fdir, "debug.json")))
                    epochs, host = d.get("num_epochs", ""), d.get("hostname", "")
                exp = expected_family(trainer)
                if exp == "?":
                    flag = "unknown trainer"
                elif src == "-":
                    flag = "no debug.json"
                elif exp is None:
                    flag = "" if not re.search(r"distal_|boundary_", noise) else "NOISE ON A CLEAN TRAINER"
                else:
                    flag = "" if exp in noise else f"EXPECTED {exp}"
                if trainer.startswith("nnUNetTrainerDriftMu0") and "Fixed" not in trainer:
                    flag = (flag + "; " if flag else "") + "legacy M2 = M1 replicate"
                rows.append(dict(dataset=ds, trainer=trainer, fold=fold[5:], state=state,
                                 noise=noise, volume_change=vc, source=src, epochs=epochs,
                                 host=host, flag=flag))
    if not rows:
        sys.exit(f"no training found under {args.root}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['dataset'][:22]:22} {r['trainer'][:40]:40} f{r['fold']} {r['state']:11} "
              f"{r['noise'][:48]:48} {r['flag']}")
    print(f"\n{len(rows)} folds -> {args.out}")


if __name__ == "__main__":
    main()
