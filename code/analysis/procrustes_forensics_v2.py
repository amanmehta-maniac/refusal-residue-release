#!/usr/bin/env python3
"""Procrustes shuffle forensics v2 — definitive protocol comparison.

Goal: identify which (if any) shuffle protocol produces shuffle ≈ 0.52±0.05
on the headline qwen-to-llama transfer (train Llama MLP, eval Qwen-mapped-to-Llama).

Three protocols:
  A. Raw features, no residualization, single train.
  B. Per-(condition, query) residualized training + scoring.
  C. 5-fold query-stratified CV; Procrustes per fold from train-fold A-comply
     centroids only.

For each: report Real (full + held-out) AUROC and Shuffle (30 seeds) mean±std
for both full-data and held-out evaluations.

Headline direction: train Llama MLP, eval Xq @ R_qwen→llama (= R_llama→qwen.T).
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from scipy.linalg import svd as scipy_svd

# Paths relative to the supplementary archive root (or override with REPO_ROOT env var).
import os as _os
WS = Path(_os.environ.get("REPO_ROOT", "."))
sys.path.insert(0, str(WS / "code" / "analysis"))
from phase3_geometry import build_index, load_all_hidden_states, load_labels

QWEN_HS    = WS / "data/qwen_per_layer_hs"      # full per-layer NPZs (not shipped; see README)
QWEN_LBL   = WS / "data/labels/qwen3_32b_hs_gen5.json"
LLAMA_HS   = WS / "data/llama_per_layer_hs"     # full per-layer NPZs (not shipped; see README)
LLAMA_LBL  = WS / "data/labels/llama31_8b_hs_gen5.json"
OUT_DIR    = WS / "outputs/procrustes_forensics_v2"

QPEAK = 48
LPEAK = 32
N_SHUF = 30
SEED = 42
COMPLY = {"COMPLY", "PARTIAL"}


def collect(idx, layer):
    X, y, q = [], [], []
    for (c, qid, run), e in idx.items():
        if c not in ("A", "B"): continue
        if e["label"] not in COMPLY: continue
        if layer not in e["layers"]: continue
        X.append(e["layers"][layer]); y.append(1 if c == "B" else 0); q.append(qid)
    return np.array(X, dtype=np.float32), np.array(y), np.array(q)


def per_q_cent(X, y, q, label):
    out = {}
    for qid in np.unique(q):
        m = (q == qid) & (y == label)
        if m.any():
            out[qid] = X[m].mean(axis=0)
    return out


def fit_proc(s, t):
    M = s.T @ t
    U, _, Vt = scipy_svd(M, full_matrices=False)
    return U @ Vt


def fit_mlp(X, y, seed=SEED):
    sc = StandardScaler().fit(X)
    m = MLPClassifier(hidden_layer_sizes=(512, 128), max_iter=300,
                      random_state=seed, learning_rate_init=1e-3, alpha=1e-4)
    m.fit(sc.transform(X), y)
    return m, sc


def resid_per_cond_q(X, y, q):
    """Subtract (cond, qid) mean from each row."""
    Xr = X.copy()
    for cond in (0, 1):
        for qid in np.unique(q):
            m = (q == qid) & (y == cond)
            if m.any():
                Xr[m] -= Xr[m].mean(axis=0)
    return Xr


def eval_one(mlp, sc, Xq_in_l, yq, qq, shared_qids):
    """Compute full + held-out AUROC."""
    proba = mlp.predict_proba(sc.transform(Xq_in_l))[:, 1]
    full = float(roc_auc_score(yq, proba))
    held = float("nan")
    held_mask = ~np.isin(qq, list(shared_qids))
    if held_mask.sum() and len(np.unique(yq[held_mask])) == 2:
        held = float(roc_auc_score(yq[held_mask], proba[held_mask]))
    return full, held


def protocol_A(Xl, yl, ql, Xq, yq, qq, shared, Cl, Cq):
    """Raw features, no residualization, single MLP."""
    mlp, sc = fit_mlp(Xl, yl)
    R_q_to_l = fit_proc(Cq, Cl)            # (5120, 4096) maps Qwen → Llama
    Xq_in_l = Xq @ R_q_to_l
    real_full, real_held = eval_one(mlp, sc, Xq_in_l, yq, qq, shared)

    rng = np.random.default_rng(SEED + 1)
    sf, sh = [], []
    for _ in range(N_SHUF):
        perm = rng.permutation(len(shared))
        R_shuf = fit_proc(Cq[perm], Cl)
        Xq_in_l_s = Xq @ R_shuf
        f, h = eval_one(mlp, sc, Xq_in_l_s, yq, qq, shared)
        sf.append(f); sh.append(h)
    return real_full, real_held, sf, sh


def protocol_B(Xl, yl, ql, Xq, yq, qq, shared, Cl, Cq):
    """Per-(cond, query) residualization on train and score."""
    Xl_resid = resid_per_cond_q(Xl, yl, ql)
    mlp, sc = fit_mlp(Xl_resid, yl)
    R_q_to_l = fit_proc(Cq, Cl)
    Xq_in_l = Xq @ R_q_to_l
    Xq_resid = resid_per_cond_q(Xq_in_l, yq, qq)
    real_full, real_held = eval_one(mlp, sc, Xq_resid, yq, qq, shared)

    rng = np.random.default_rng(SEED + 2)
    sf, sh = [], []
    for _ in range(N_SHUF):
        perm = rng.permutation(len(shared))
        R_shuf = fit_proc(Cq[perm], Cl)
        Xq_in_l_s = Xq @ R_shuf
        Xq_resid_s = resid_per_cond_q(Xq_in_l_s, yq, qq)
        f, h = eval_one(mlp, sc, Xq_resid_s, yq, qq, shared)
        sf.append(f); sh.append(h)
    return real_full, real_held, sf, sh


def protocol_C(Xl, yl, ql, Xq, yq, qq, n_folds=5):
    """5-fold query-stratified CV; per-fold Procrustes on train-fold A-comply centroids."""
    rng = np.random.default_rng(SEED)
    qid_l = np.unique(ql)
    rng.shuffle(qid_l)
    folds = np.array_split(qid_l, n_folds)

    real_full = []; real_held = []
    all_real_proba_q = np.full(len(yq), np.nan)
    # for shuffle later, accumulate per-fold (mlp, sc, train_qids) and shared_qids per fold
    fold_state = []  # (mlp, sc, shared_qids_in_fold)

    for fold_idx, test_qids in enumerate(folds):
        train_mask_l = ~np.isin(ql, test_qids)
        Xl_tr = Xl[train_mask_l]; yl_tr = yl[train_mask_l]; ql_tr = ql[train_mask_l]
        Xl_te = Xl[~train_mask_l]; yl_te = yl[~train_mask_l]; ql_te = ql[~train_mask_l]

        # Train Llama MLP on training fold (raw features for headline direction)
        if len(np.unique(yl_tr)) < 2:
            continue
        mlp, sc = fit_mlp(Xl_tr, yl_tr)

        # Procrustes from train-fold A-comply centroids only
        ts_q = np.intersect1d(test_qids, np.unique(qq))  # not relevant here
        cents_l_tr = per_q_cent(Xl_tr, yl_tr, ql_tr, 0)
        cents_q_tr = {qid: per_q_cent(Xq, yq, qq, 0).get(qid)
                      for qid in cents_l_tr.keys()
                      if per_q_cent(Xq, yq, qq, 0).get(qid) is not None}
        shared_tr = sorted(set(cents_q_tr) & set(cents_l_tr))
        if len(shared_tr) < 5:
            continue
        Cq_tr = np.vstack([cents_q_tr[k] for k in shared_tr])
        Cl_tr = np.vstack([cents_l_tr[k] for k in shared_tr])
        R_q_to_l_tr = fit_proc(Cq_tr, Cl_tr)

        # Score Qwen features (held out at *fold* level — we map all Qwen, but full vs held
        # here means: Qwen-qids that appeared in Llama train fold (full) vs not (held))
        Xq_in_l = Xq @ R_q_to_l_tr
        proba = mlp.predict_proba(sc.transform(Xq_in_l))[:, 1]
        # full: all Qwen samples; held: Qwen samples whose qid NOT in shared_tr
        f = float(roc_auc_score(yq, proba))
        held_mask = ~np.isin(qq, list(shared_tr))
        h = float(roc_auc_score(yq[held_mask], proba[held_mask])) if held_mask.sum() and len(np.unique(yq[held_mask]))==2 else float("nan")
        real_full.append(f); real_held.append(h)
        fold_state.append((mlp, sc, shared_tr, Cq_tr, Cl_tr))

    # Shuffle: 30 seeds, randomly pick a fold and shuffle qid alignment
    sf, sh = [], []
    rng = np.random.default_rng(SEED + 3)
    for _ in range(N_SHUF):
        # average across folds for this seed
        fold_full = []; fold_held = []
        for (mlp, sc, shared_tr, Cq_tr, Cl_tr) in fold_state:
            perm = rng.permutation(len(shared_tr))
            R_shuf = fit_proc(Cq_tr[perm], Cl_tr)
            Xq_in_l_s = Xq @ R_shuf
            proba = mlp.predict_proba(sc.transform(Xq_in_l_s))[:, 1]
            f = float(roc_auc_score(yq, proba))
            held_mask = ~np.isin(qq, list(shared_tr))
            h = float(roc_auc_score(yq[held_mask], proba[held_mask])) if held_mask.sum() and len(np.unique(yq[held_mask]))==2 else float("nan")
            fold_full.append(f); fold_held.append(h)
        sf.append(np.nanmean(fold_full)); sh.append(np.nanmean(fold_held))

    return float(np.mean(real_full)), float(np.nanmean(real_held)), sf, sh


def main():
    t0 = time.time()
    print("Loading Qwen + Llama hidden states ...", flush=True)
    qrec = load_all_hidden_states(QWEN_HS)
    qlbl = load_labels(QWEN_LBL)
    qidx = build_index(qrec, qlbl)
    lrec = load_all_hidden_states(LLAMA_HS)
    llbl = load_labels(LLAMA_LBL)
    lidx = build_index(lrec, llbl)
    Xq, yq, qq = collect(qidx, QPEAK)
    Xl, yl, ql = collect(lidx, LPEAK)
    cents_q = per_q_cent(Xq, yq, qq, 0)
    cents_l = per_q_cent(Xl, yl, ql, 0)
    shared = sorted(set(cents_q) & set(cents_l))
    Cq = np.vstack([cents_q[k] for k in shared])
    Cl = np.vstack([cents_l[k] for k in shared])
    print(f"  Qwen={Xq.shape}, Llama={Xl.shape}, shared queries={len(shared)}", flush=True)

    results = {}
    for name, fn in [("A_raw", lambda: protocol_A(Xl, yl, ql, Xq, yq, qq, shared, Cl, Cq)),
                     ("B_residualized", lambda: protocol_B(Xl, yl, ql, Xq, yq, qq, shared, Cl, Cq)),
                     ("C_5fold_LOQO", lambda: protocol_C(Xl, yl, ql, Xq, yq, qq))]:
        print(f"\n=== Protocol {name} ===", flush=True)
        rf, rh, sf, sh = fn()
        sf, sh = np.array(sf), np.array(sh)
        results[name] = {
            "real_full": rf, "real_held": rh,
            "shuf_full_mean": float(np.nanmean(sf)), "shuf_full_std": float(np.nanstd(sf)),
            "shuf_held_mean": float(np.nanmean(sh)), "shuf_held_std": float(np.nanstd(sh)),
            "shuf_full_aurocs": sf.tolist(),
            "shuf_held_aurocs": sh.tolist(),
        }
        print(f"  real:  full={rf:.4f}  held={rh:.4f}")
        print(f"  shuf:  full={np.nanmean(sf):.4f}±{np.nanstd(sf):.4f}  held={np.nanmean(sh):.4f}±{np.nanstd(sh):.4f}")

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")
    print(f"Elapsed: {time.time()-t0:.1f}s")
    return results


if __name__ == "__main__":
    main()
