#!/usr/bin/env python3
"""Are the checkpoints the ones that produced the study's scores?

For every (trainer, fold) under Dataset100 it checks, without training anything:

  1. integrity   checkpoint_final.pth loads; its stored epoch = num_epochs (500).
  2. noise       the noise it REALLY trained on (noise_manifest.json, else debug.json).
  3. provenance  every score row of that (trainer, fold) in results/metrics.csv and
                 results_seeds/*/metrics.csv was computed with THIS file
                 (column checkpoint_mtime = mtime of the checkpoint at scoring time).
  4. predictions validation/ holds one prediction per case of the fold, written AFTER the
                 checkpoint (nnU-Net writes them at the end of training).
  5. --repredict K (GPU, a few minutes): re-predicts K validation cases with the checkpoint
                 and compares with the stored prediction (Dice; >= 0.99 expected, inference
                 is not bit-exact on GPU).

It also writes a short sha256 per checkpoint: run it on another machine (the Mac) and
pass --compare to tell whether both machines hold the same files.

    python cluster/verify_checkpoints.py                         # checks 1-4
    python cluster/verify_checkpoints.py --repredict 2           # + check 5
    python cluster/verify_checkpoints.py --hash-only --out mac_hashes.csv   (on the Mac)
    python cluster/verify_checkpoints.py --compare mac_hashes.csv

Output: results/checkpoint_audit.csv, one line per fold, column `status` = OK / WARN / FAIL
with the reasons. Exit code 1 if any FAIL.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import tempfile

TRAINERS = [  # the models the comparisons need (prefix match on the folder name)
    "nnUNetTrainerStd", "nnUNetTrainerDegradedOmissionOnly", "nnUNetTrainerDriftMu0",
]
DATASET = "Dataset100_PARSE"
PLANS_CFG = "__nnUNetPlans__3d_fullres"


def sha(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()[:n]


def noise_of(fold_dir):
    man = os.path.join(fold_dir, "noise_manifest.json")
    if os.path.exists(man):
        return json.dumps(json.load(open(man)).get("pipeline"))
    dbg = os.path.join(fold_dir, "debug.json")
    if os.path.exists(dbg):
        return str(json.load(open(dbg)).get("degradation_pipeline", "none"))
    return "?"


def score_mtimes(trainer, fold):
    """checkpoint_mtime values of every score row of (trainer, fold), per metrics file."""
    out = {}
    for path in ["results/metrics.csv", *glob.glob("results_seeds/*/metrics.csv")]:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for r in csv.DictReader(f):
                if r.get("trainer") == trainer and r.get("fold") == str(fold) \
                        and r.get("dataset") == "100" and r.get("checkpoint_mtime"):
                    out.setdefault(path, set()).add(float(r["checkpoint_mtime"]))
    return out


def val_cases(fold):
    pre = os.environ.get("nnUNet_preprocessed", "nnUNet_data/nnUNet_preprocessed")
    splits = json.load(open(os.path.join(pre, DATASET, "splits_final.json")))
    return list(splits[fold]["val"])


def repredict(model_dir, fold, cases, val_dir):
    import nibabel as nib
    import numpy as np
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                           perform_everything_on_device=True,
                           device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                           verbose=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(model_dir, use_folds=(fold,),
                                              checkpoint_name="checkpoint_final.pth")
    dices = []
    with tempfile.TemporaryDirectory() as tmp:
        ins = [[os.path.join(raw, DATASET, "imagesTr", f"{c}_0000.nii.gz")] for c in cases]
        outs = [os.path.join(tmp, f"{c}.nii.gz") for c in cases]
        pred.predict_from_files(ins, outs, save_probabilities=False, overwrite=True,
                                num_processes_preprocessing=1, num_processes_segmentation_export=1)
        for c, o in zip(cases, outs):
            a = np.asarray(nib.load(o).dataobj) > 0
            b = np.asarray(nib.load(os.path.join(val_dir, f"{c}.nii.gz")).dataobj) > 0
            dices.append(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
    return min(dices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("nnUNet_results", "nnUNet_data/nnUNet_results"))
    ap.add_argument("--out", default="results/checkpoint_audit.csv")
    ap.add_argument("--repredict", type=int, default=0, help="re-predict K validation cases (GPU)")
    ap.add_argument("--hash-only", action="store_true", help="only the sha256 (other machine)")
    ap.add_argument("--compare", help="CSV written by --hash-only on the other machine")
    ap.add_argument("--epochs", type=int, default=500)
    args = ap.parse_args()

    other = {}
    if args.compare:
        with open(args.compare) as f:
            other = {(r["trainer"], r["fold"]): r["sha256"] for r in csv.DictReader(f)}

    rows, failed = [], False
    for tdir in sorted(glob.glob(os.path.join(args.root, DATASET, f"*{PLANS_CFG}"))):
        trainer = os.path.basename(tdir).split("__")[0]
        if not any(trainer.startswith(t) for t in TRAINERS):
            continue
        for fdir in sorted(glob.glob(os.path.join(tdir, "fold_[0-9]"))):
            fold = int(fdir[-1])
            ck = os.path.join(fdir, "checkpoint_final.pth")
            if not os.path.exists(ck):
                continue
            r = dict(trainer=trainer, fold=fold, sha256=sha(ck), mtime=os.path.getmtime(ck))
            if args.hash_only:
                rows.append(r)
                print(trainer, fold, r["sha256"])
                continue
            fail, warn = [], []
            # 1. integrity
            try:
                import torch
                state = torch.load(ck, map_location="cpu", weights_only=False)
                r["epoch"] = int(state.get("current_epoch", -1))
                if r["epoch"] != args.epochs:      # +-1 depending on the nnU-Net version
                    warn.append(f"stored epoch {r['epoch']} (expected {args.epochs})")
                del state
            except Exception as e:                               # noqa: BLE001
                r["epoch"] = ""
                fail.append(f"does not load: {e}")
            # 2. noise
            r["noise"] = noise_of(fdir)
            if r["noise"] == "?":
                warn.append("no debug.json / noise_manifest.json")
            # 3. provenance of the scores
            mt = score_mtimes(trainer, fold)
            r["score_files"] = ";".join(sorted(mt))
            if not mt:
                warn.append("no score row")
            for path, values in mt.items():
                if any(abs(v - r["mtime"]) > 2 for v in values):
                    fail.append(f"{path}: scored with ANOTHER checkpoint (mtime differs)")
            # 4. predictions
            val_dir = os.path.join(fdir, "validation")
            try:
                cases = val_cases(fold)
                have = [c for c in cases if os.path.exists(os.path.join(val_dir, f"{c}.nii.gz"))]
                r["val_preds"] = f"{len(have)}/{len(cases)}"
                if len(have) < len(cases):
                    fail.append(f"validation predictions {len(have)}/{len(cases)}")
                elif any(os.path.getmtime(os.path.join(val_dir, f"{c}.nii.gz")) < r["mtime"] - 2
                         for c in have):
                    fail.append("validation predictions OLDER than the checkpoint")
            except FileNotFoundError as e:
                r["val_preds"] = ""
                warn.append(f"splits/validation not found: {e}")
                have = []
            # 5. re-prediction
            if args.repredict and have:
                d = repredict(tdir, fold, have[:args.repredict], val_dir)
                r["repredict_min_dice"] = round(float(d), 4)
                if d < 0.99:
                    fail.append(f"re-prediction differs (Dice {d:.3f})")
            # other machine
            if other:
                o = other.get((trainer, str(fold)))
                r["same_as_other"] = "" if o is None else (o == r["sha256"])
                if o is not None and o != r["sha256"]:
                    warn.append("different file on the other machine")
            r["status"] = "FAIL" if fail else "WARN" if warn else "OK"
            r["reasons"] = "; ".join(fail + warn)
            failed |= bool(fail)
            rows.append(r)
            print(f"{r['status']:4} {trainer:42} f{fold} {r['sha256']} {r['noise'][:40]:40} {r['reasons']}")
    if not rows:
        sys.exit("no checkpoint found")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} folds -> {args.out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
