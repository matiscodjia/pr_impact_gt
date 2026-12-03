#!/usr/bin/env python3
"""Where does the annotation convention settle in the network? Layer-wise linear CKA.

Question. Two networks trained on different conventions (R* vs omission) disagree on thin
branches. Is the difference in how they SEE the image (encoder) or only in how they DRAW
the mask (last decoder layers)? Two networks of the SAME convention, differing only by
the training seed, give the floor: a cross-convention difference means something only
where it falls below that floor.

Protocol (fixed before looking at the result):
  1. Patches. In the validation cases of the fold (seen by none of the networks), centres
     are drawn in four classes, in the nnU-Net preprocessed space of R*:
       trunk  : vessel centreline, local radius >= 4 mm
       medium : centreline, radius in [1.5, 3) mm
       thin   : centreline, radius < 1.5 mm AND removed by the omission reference R-
       lung   : no vessel within 6 mm, a vessel within 15 mm (inside the lung)
       (lung also: smoothed density < -600 HU -- PARSE annotates arteries only, so veins,
        heart and chest wall carry no label)
     N_PER_CLASS centres per case and class (fixed seed, >= 20 mm apart); the values that
     define the class are written per patch (patches_f*.csv) and summarised in the log. The input is one
     nnU-Net patch (plans patch_size) centred on each centre; the SAME patches go through
     every network.
  2. Features. Each encoder stage and each decoder stage is hooked; the feature vector of
     a patch at a layer = mean of the feature map over the 3x3x3 neighbourhood of the
     centre (the centre maps to the centre of every feature map).
  3. Linear CKA (Kornblith et al., ICML 2019) between two networks, per layer, on the
     centred features of all patches; also on the thin patches only. Also the debiased
     estimator (column cka_debiased): the plain one is inflated when patches ~ channels.
  4. Floor = CKA of the same-convention pairs. 95 % intervals by bootstrap over CASES.
  5. Class similarity (the table of the talk): per network and layer, mean cosine
     similarity between the patches of two classes (features centred per layer).

The convention of a network is read from what it REALLY trained on (noise_manifest.json /
debug.json), never from its name -- see the M2 configuration bug of 2026-11.

Runs on the GPU node, after cluster/verify_checkpoints.py (models with status FAIL in
results/checkpoint_audit.csv are refused):

    python analysis/cka_layers.py --folds 0 1
    python analysis/cka_layers.py --folds 0 --n-per-class 2 --max-cases 3   # quick trial

Outputs (results/cka/): patches_f{k}.csv, cka_f{k}.csv (fold, layer, model_a, model_b,
pair = same/cross, subset, cka, lo, hi), class_similarity_f{k}.csv, cka_layers.png.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

DATASET = "Dataset100_PARSE"
CFG = "3d_fullres"
CLASSES = ["trunk", "medium", "thin", "lung"]
SHORT = {  # trainer -> short name (convention is read from the run, not from here)
    "nnUNetTrainerStd": "M0", "nnUNetTrainerStd_s1": "M0_s1", "nnUNetTrainerStd_s2": "M0_s2",
    "nnUNetTrainerDegradedOmissionOnly": "M1", "nnUNetTrainerDegradedOmissionOnly_s1": "M1_s1",
    "nnUNetTrainerDegradedOmissionOnly_s2": "M1_s2",
    "nnUNetTrainerDriftMu0": "M1rep", "nnUNetTrainerDriftMu0_s1": "M1rep_s1",   # legacy M2 = omission
    "nnUNetTrainerDriftMu0_s2": "M1rep_s2",
    "nnUNetTrainerDriftMu0Fixed": "M2", "nnUNetTrainerDriftMu0Fixed_s1": "M2_s1",
}


# ---------------------------------------------------------------------------- conventions
def convention(fold_dir):
    for name, key in (("noise_manifest.json", "pipeline"), ("debug.json", "degradation_pipeline")):
        p = os.path.join(fold_dir, name)
        if os.path.exists(p):
            txt = str(json.load(open(p)).get(key, "none"))
            for fam, conv in (("distal_omission", "omission"), ("boundary_drift", "drift")):
                if fam in txt:
                    return conv
            return "R*"
    return None


def audit_failures(path="results/checkpoint_audit.csv"):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return {(r["trainer"], int(r["fold"])) for r in csv.DictReader(f) if r["status"] == "FAIL"}


# ---------------------------------------------------------------------------- patches
def pick_centres(star, omitted, hu, spacing, n, rng, min_sep_mm=20.0):
    """Centres per class + diagnostics (checked values, written to patches_f*.csv).

    PARSE annotates the pulmonary ARTERIES only: veins, heart and chest wall carry no label,
    so "lung" also requires air at the centre (smoothed density < -600 HU)."""
    from scipy.ndimage import uniform_filter
    edt_in = distance_transform_edt(star, sampling=spacing)
    medial = star & (edt_in >= maximum_filter(edt_in, size=3) - 1e-6)
    edt_out = distance_transform_edt(~star, sampling=spacing)
    cand = {
        "trunk": medial & (edt_in >= 4.0),
        "medium": medial & (edt_in >= 1.5) & (edt_in < 3.0),
        "thin": medial & (edt_in < 1.5) & omitted,
        "lung": (~star) & (edt_out >= 6.0) & (edt_out <= 15.0)
                & (uniform_filter(hu, size=5) < -600),
    }
    out = []
    for cls in CLASSES:
        pts = np.argwhere(cand[cls])
        rng.shuffle(pts)
        chosen = []
        for p in pts:
            if all(np.linalg.norm((p - q) * spacing) >= min_sep_mm for q in chosen):
                chosen.append(p)
            if len(chosen) == n:
                break
        for p in chosen:
            c = tuple(int(v) for v in p)
            out.append((cls, c, dict(in_star=bool(star[c]), removed=bool(omitted[c]),
                                     radius_mm=round(float(edt_in[c]), 2),
                                     dist_to_vessel_mm=round(float(edt_out[c]), 2),
                                     hu=round(float(hu[c])))))
    return out


def crop(data, centre, size):
    """data (C, Z, Y, X); patch of `size` centred on `centre`, zero-padded."""
    out = np.zeros((data.shape[0], *size), dtype=np.float32)
    src, dst = [], []
    for c, s, L in zip(centre, size, data.shape[1:]):
        a = c - s // 2
        lo, hi = max(a, 0), min(a + s, L)
        src.append(slice(lo, hi))
        dst.append(slice(lo - a, hi - a))
    out[(slice(None), *dst)] = data[(slice(None), *src)]
    return out


# ---------------------------------------------------------------------------- features
def load_network(model_dir, fold, device):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    pred = nnUNetPredictor(device=torch.device(device), verbose=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(model_dir, use_folds=(fold,),
                                              checkpoint_name="checkpoint_final.pth")
    net = pred.network
    net.load_state_dict(pred.list_of_parameters[0])
    return net.to(device).eval()


def layers_of(net):
    out = [(f"enc{i}", m) for i, m in enumerate(net.encoder.stages)]
    out += [(f"dec{i}", m) for i, m in enumerate(net.decoder.stages)]
    return out


def features(net, patches, device, batch=4):
    import torch
    named = layers_of(net)
    store = {n: [] for n, _ in named}
    hooks = []
    for n, m in named:
        def hook(_m, _i, o, n=n):
            z, y, x = (s // 2 for s in o.shape[2:])
            sl = [slice(max(c - 1, 0), c + 2) for c in (z, y, x)]
            store[n].append(o[:, :, sl[0], sl[1], sl[2]].float().mean(dim=(2, 3, 4)).cpu().numpy())
        hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        for i in range(0, len(patches), batch):
            net(torch.from_numpy(np.stack(patches[i:i + batch])).to(device))
    for h in hooks:
        h.remove()
    return {n: np.concatenate(v) for n, v in store.items()}, [n for n, _ in named]


# ---------------------------------------------------------------------------- CKA
def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / den) if den > 0 else np.nan


def debiased_cka(X, Y):
    """Linear CKA with the unbiased HSIC estimator (Song et al. 2012; Nguyen et al. 2021):
    the plain estimator is inflated when the number of patches is not >> the channels."""
    def hsic_u(K, L):
        n = K.shape[0]
        K, L = K.copy(), L.copy()
        np.fill_diagonal(K, 0)
        np.fill_diagonal(L, 0)
        one = np.ones(n)
        return (np.trace(K @ L) + (one @ K @ one) * (one @ L @ one) / ((n - 1) * (n - 2))
                - 2 * (one @ K @ L @ one) / (n - 2)) / (n * (n - 3))
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    K, L = X @ X.T, Y @ Y.T
    den = np.sqrt(hsic_u(K, K) * hsic_u(L, L))
    return float(hsic_u(K, L) / den) if den > 0 else np.nan


def boot_cka(X, Y, case_idx, n_boot, rng):
    cases = np.unique(case_idx)
    by_case = {c: np.where(case_idx == c)[0] for c in cases}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([by_case[c] for c in rng.choice(cases, len(cases))])
        vals.append(linear_cka(X[idx], Y[idx]))
    return np.nanpercentile(vals, [2.5, 97.5])


def class_similarity(F, labels):
    Z = F - F.mean(0)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    S = Z @ Z.T
    out = {}
    for a in CLASSES:
        for b in CLASSES:
            ia, ib = np.where(labels == a)[0], np.where(labels == b)[0]
            if len(ia) and len(ib):
                block = S[np.ix_(ia, ib)]
                if a == b:
                    block = block[~np.eye(len(ia), dtype=bool)] if len(ia) > 1 else block
                out[(a, b)] = float(np.mean(block))
    return out


# ---------------------------------------------------------------------------- main
def run_fold(fold, args, rng):
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = os.environ.get("nnUNet_results", "nnUNet_data/nnUNet_results")
    raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    pre = os.environ.get("nnUNet_preprocessed", "nnUNet_data/nnUNet_preprocessed")

    # models of this fold: finished, convention known, not FAIL in the audit
    failures = audit_failures()
    if failures is None and not args.force:
        raise SystemExit("results/checkpoint_audit.csv missing: run cluster/verify_checkpoints.py "
                         "first (or --force)")
    models = []
    for tdir in sorted(glob.glob(os.path.join(res, DATASET, f"*__nnUNetPlans__{CFG}"))):
        trainer = os.path.basename(tdir).split("__")[0]
        fdir = os.path.join(tdir, f"fold_{fold}")
        if trainer not in SHORT or not os.path.exists(os.path.join(fdir, "checkpoint_final.pth")):
            continue
        if failures and (trainer, fold) in failures:
            print(f"  {trainer} fold {fold}: FAIL in the audit -> skipped")
            continue
        conv = convention(fdir)
        if conv is None:
            print(f"  {trainer} fold {fold}: no debug.json -> convention unknown, skipped")
            continue
        models.append((SHORT[trainer], trainer, tdir, conv))
    print(f"fold {fold}: " + ", ".join(f"{m[0]}[{m[3]}]" for m in models))

    # patches (preprocessed space of the plans)
    plans_dir = models[0][2]
    pm = PlansManager(os.path.join(plans_dir, "plans.json"))
    cm = pm.get_configuration(CFG)
    ds_json = json.load(open(os.path.join(plans_dir, "dataset.json")))
    spacing = np.array(cm.spacing, dtype=float)
    size = tuple(int(s) for s in cm.patch_size)
    prep = cm.preprocessor_class(verbose=False)
    fg = pm.plans["foreground_intensity_properties_per_channel"]["0"]
    cases = json.load(open(os.path.join(pre, DATASET, "splits_final.json")))[fold]["val"]
    if args.max_cases:
        cases = cases[:args.max_cases]
    patches, meta, views = [], [], []
    for case in cases:
        img = [os.path.join(raw, DATASET, "imagesTr", f"{case}_0000.nii.gz")]
        data, seg_star, _ = prep.run_case(img, os.path.join(raw, DATASET, "labelsTr", f"{case}.nii.gz"),
                                          pm, cm, ds_json)
        _, seg_om, _ = prep.run_case(img, os.path.join(raw, DATASET, args.omission_dir, f"{case}.nii.gz"),
                                     pm, cm, ds_json)
        star, om = seg_star[0] > 0, seg_om[0] > 0
        hu = data[0] * fg["std"] + fg["mean"]
        for cls, c, diag in pick_centres(star, star & ~om, hu, spacing, args.n_per_class, rng):
            patches.append(crop(data, c, size))
            meta.append(dict(fold=fold, case=case, cls=cls, z=c[0], y=c[1], x=c[2], **diag))
            if sum(v["cls"] == cls for v in views) < 6:     # visual check: 6 per class
                lab = crop(np.stack([star, om]).astype(np.float32), c, size)
                views.append(dict(cls=cls, case=case, ct=patches[-1][0], star=lab[0] > 0,
                                  om=lab[1] > 0))
        print(f"  {case}: {sum(m['case'] == case for m in meta)} patches", flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"patches_f{fold}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    plot_patches(views, os.path.join(args.out, f"patches_f{fold}.png"))
    labels = np.array([m["cls"] for m in meta])
    import pandas as pd
    diag = pd.DataFrame(meta).groupby("cls")[["in_star", "removed", "radius_mm",
                                               "dist_to_vessel_mm", "hu"]].mean()
    print("  check (mean per class): in_star, removed, radius_mm, dist_to_vessel_mm, HU")
    print(diag.round(2).to_string())
    case_idx = np.array([m["case"] for m in meta])

    # features of every network on the same patches
    feats, layer_names = {}, None
    for short, trainer, tdir, conv in models:
        net = load_network(tdir, fold, device)
        feats[short], layer_names = features(net, patches, device)
        del net
        torch.cuda.empty_cache() if device == "cuda" else None
        print(f"  features {short}", flush=True)
    np.savez_compressed(os.path.join(args.out, f"features_f{fold}.npz"),
                        **{f"{m}__{l}": feats[m][l] for m in feats for l in layer_names})

    conv_of = {m[0]: m[3] for m in models}
    rows = []
    names = [m[0] for m in models]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair = "same" if conv_of[a] == conv_of[b] else "cross"
            for subset, sel in (("all", np.ones(len(labels), bool)), ("thin", labels == "thin")):
                if sel.sum() < 10:
                    continue
                for layer in layer_names:
                    X, Y = feats[a][layer][sel], feats[b][layer][sel]
                    lo, hi = boot_cka(X, Y, case_idx[sel], args.n_boot, rng)
                    rows.append(dict(fold=fold, layer=layer, model_a=a, model_b=b,
                                     conv_a=conv_of[a], conv_b=conv_of[b], pair=pair, subset=subset,
                                     cka=round(linear_cka(X, Y), 5), lo=round(lo, 5), hi=round(hi, 5),
                                     cka_debiased=round(debiased_cka(X, Y), 5)))
    with open(os.path.join(args.out, f"cka_f{fold}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    sim_rows = []
    for m in names:
        for layer in layer_names:
            for (a, b), v in class_similarity(feats[m][layer], labels).items():
                sim_rows.append(dict(fold=fold, model=m, convention=conv_of[m], layer=layer,
                                     class_a=a, class_b=b, similarity=round(v, 4)))
    with open(os.path.join(args.out, f"class_similarity_f{fold}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sim_rows[0]))
        w.writeheader()
        w.writerows(sim_rows)
    return rows, sim_rows, layer_names


def plot_patches(views, out_png):
    """Visual check of the patch classes: central axial slice of each patch (the slice the
    network's centre sees), R* contour in green, part removed by the omission in red."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = 6
    fig, axes = plt.subplots(len(CLASSES), ncol, figsize=(2.2 * ncol, 2.4 * len(CLASSES)))
    for i, cls in enumerate(CLASSES):
        vs = [v for v in views if v["cls"] == cls]
        for j in range(ncol):
            ax = axes[i, j]
            ax.axis("off")
            if j >= len(vs):
                continue
            v = vs[j]
            z = v["ct"].shape[0] // 2
            h, w = v["ct"].shape[1:]
            ys, xs = slice(h // 2 - 24, h // 2 + 24), slice(w // 2 - 24, w // 2 + 24)
            ax.imshow(v["ct"][z][ys, xs], cmap="gray")
            ax.contour(v["star"][z][ys, xs], levels=[0.5], colors="#1DB954", linewidths=1)
            removed = v["star"][z] & ~v["om"][z]
            if removed[ys, xs].any():
                ax.contour(removed[ys, xs], levels=[0.5], colors="#F0394A", linewidths=1.2)
            ax.plot(24, 24, "+", color="#FF8A1F", ms=12, mew=2)
            ax.set_title(f"{cls} · {v['case'][-4:]}", fontsize=8)
    fig.suptitle("Patch centres (orange +), 48x48 voxels around it; green = R*, red = removed in R-")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def plot(all_rows, all_sim, layer_names, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.DataFrame(all_rows)
    sim = pd.DataFrame(all_sim)
    x = {l: i for i, l in enumerate(layer_names)}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, subset in zip(axes[:2], ("all", "thin")):
        d = df[df.subset == subset]
        for (fold, a, b), g in d.groupby(["fold", "model_a", "model_b"]):
            g = g.sort_values("layer", key=lambda s: s.map(x))
            col = "#9AA3AE" if g.pair.iloc[0] == "same" else "#C8102E"
            ax.plot(g.layer.map(x), g.cka, color=col, lw=1.5, alpha=0.8)
        ax.set_xticks(range(len(layer_names)), layer_names, rotation=45)
        ax.set_ylabel("linear CKA")
        ax.set_title(f"{subset} patches — grey: same convention (floor), red: cross")
    t = sim[(sim.class_a == "thin") & (sim.class_b == "lung")]
    for (fold, m), g in t.groupby(["fold", "model"]):
        g = g.sort_values("layer", key=lambda s: s.map(x))
        col = {"R*": "#1A5FD6", "omission": "#C8102E", "drift": "#0B7A3B"}[g.convention.iloc[0]]
        axes[2].plot(g.layer.map(x), g.similarity, color=col, lw=1.5, alpha=0.8)
    axes[2].set_xticks(range(len(layer_names)), layer_names, rotation=45)
    axes[2].set_title("similarity thin ↔ lung (blue R*, red omission, green drift)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n-per-class", type=int, default=10)
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--omission-dir", default="labelsTr_GT_minus_omission",
                    help="labels of the omission reference R- (to find the omitted thin branches)")
    ap.add_argument("--out", default="results/cka")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="run without checkpoint_audit.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    all_rows, all_sim, layers = [], [], None
    for fold in args.folds:
        r, s, layers = run_fold(fold, args, rng)
        all_rows += r
        all_sim += s
    plot(all_rows, all_sim, layers, os.path.join(args.out, "cka_layers.png"))
    print(f"-> {args.out}/")


if __name__ == "__main__":
    main()
