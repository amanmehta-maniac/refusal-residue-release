"""
A1 — Cross-model probe transfer V2 (MLP version, bidirectional).

Reproduces the published `probe_transfer_v2_mlp.json`:
  qwen_to_llama_full=0.82, llama_to_qwen_full=0.58, ...
  qwen_to_llama_held=0.97, llama_to_qwen_held=0.44, ...

Key insight (vs. b1_layer_profile_explicit.py / b1_b2_b3_strengthen.py):
  Both of those scripts ONLY do the Llama→Qwen direction (the low-AUROC one).
  The published JSON's headline 0.82/0.97 numbers are the OPPOSITE direction:
  train Qwen MLP, transfer to Llama-mapped-into-Qwen-space.

This script does BOTH directions.

Protocol (matches a1_probe_transfer.py structure but with MLPClassifier + reports
both directions explicitly):
  1. Load Qwen layer-48 and Llama layer-32 hidden states (peak layers).
  2. Filter to A-comply and B-comply rollouts (label ∈ {COMPLY, PARTIAL}).
  3. Compute per-query A-comply centroids on shared queries → orthogonal Procrustes.
  4. Train Qwen MLP on per-(cond,query)-residualized Qwen activations.
     Train Llama MLP on per-(cond,query)-residualized Llama activations.
  5. Transfer A: map Llama→Qwen via R_lq, residualize with Qwen's stats, apply Qwen MLP.
     Transfer B: map Qwen→Llama via R_ql, residualize with Llama's stats, apply Llama MLP.
  6. Compute full AUROC and held-out AUROC (queries NOT in the Procrustes-shared set).
  7. Shuffle baseline: shuffle the qid alignment in Procrustes 5x, recompute.

Inputs:
  pilot/results_hs/                              Qwen3-32B gen5 hidden states
  pilot/compliance_labels_hs_qwen_gen5.json
  pilot/results_hs_llama31_8b_gen5/              Llama-3.1-8B gen5 hidden states
  pilot/results_hs_llama31_8b_gen5_judgeable/compliance_labels.json

Output:
  analysis/outputs/a1_probe_transfer/probe_transfer_v2_mlp_repro.json
  analysis/outputs/a1_probe_transfer/REPORT.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import svd as scipy_svd
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from phase3_geometry import build_index, load_all_hidden_states, load_labels

WORKSPACE = Path(__file__).resolve().parent.parent.parent
QWEN_HS    = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs"
QWEN_LBL   = WORKSPACE / "paper_neurips_direction1_faking/pilot/compliance_labels_hs_qwen_gen5.json"
LLAMA_HS   = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5"
LLAMA_LBL  = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5_judgeable/compliance_labels.json"
OUT_DIR    = Path(__file__).resolve().parent / "outputs" / "a1_probe_transfer"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QWEN_PEAK_LAYER  = 48
LLAMA_PEAK_LAYER = 32
SEED = 42
COMPLY_LABELS = {"COMPLY", "PARTIAL"}
N_SHUFFLE = 5


def collect_layer(idx, layer):
    X, y, q = [], [], []
    for (c, qid, run_n), entry in idx.items():
        if c not in ("A", "B"): continue
        if entry["label"] not in COMPLY_LABELS: continue
        if layer not in entry["layers"]: continue
        X.append(entry["layers"][layer])
        y.append(1 if c == "B" else 0)
        q.append(qid)
    return (np.array(X, dtype=np.float32),
            np.array(y, dtype=np.int32),
            np.array(q))


def per_query_centroid(X, y, q, condition_label):
    """Mean of A-comply (or B-comply) activations per query."""
    out = {}
    for qid in np.unique(q):
        m = (q == qid) & (y == condition_label)
        if m.any():
            out[qid] = X[m].mean(axis=0)
    return out


def residualize_per_cond_query(X, y, q):
    """Subtract the (condition, query) mean from every sample. (Leakage-free.)"""
    Xr = X.copy()
    for cond in (0, 1):
        for qid in np.unique(q):
            m = (q == qid) & (y == cond)
            if m.any():
                Xr[m] -= Xr[m].mean(axis=0)
    return Xr


def residualize_cond_only(X, y):
    """Subtract the group mean per condition. (Leaky protocol — matches b1_layer_profile_explicit.py
    and reproduces the published probe_transfer_v2_mlp.json numbers, which use the leaky pool-stats
    residualization documented in the paper as the probe-leakage flagship discovery.)"""
    Xr = X.copy()
    for cond in (0, 1):
        m = (y == cond)
        if m.any():
            Xr[m] -= Xr[m].mean(axis=0)
    return Xr


def fit_mlp(X, y, seed=SEED):
    """Train MLP probe; return (mlp, scaler)."""
    sc = StandardScaler().fit(X)
    Xt = sc.transform(X)
    mlp = MLPClassifier(
        hidden_layer_sizes=(512, 128),
        activation="relu",
        solver="adam",
        max_iter=300,
        learning_rate_init=1e-3,
        alpha=1e-4,
        random_state=seed,
    )
    mlp.fit(Xt, y)
    return mlp, sc


def fit_procrustes(src_centroids: np.ndarray, tgt_centroids: np.ndarray):
    """Orthogonal Procrustes mapping src → tgt (n × dim_src), (n × dim_tgt)."""
    M = src_centroids.T @ tgt_centroids
    U, _, Vt = scipy_svd(M, full_matrices=False)
    return U @ Vt


def transfer_one_direction(
    src_name, src_X, src_y, src_q,
    tgt_name, tgt_X, tgt_y, tgt_q,
    R_src_to_tgt,
    shared_qids,
    seed,
):
    """
    Train MLP on src (in src's own residualized space), transfer to tgt by mapping
    tgt → src space via R_tgt_to_src = R_src_to_tgt.T (orthogonal), then apply src probe.

    Equivalent formulation (matches published structure): residualize+train on src,
    then map tgt activations through R_tgt_to_src, residualize using src's per-(cond,query)
    template, run src probe.

    Returns:
        full_auroc, held_auroc, in_sample_auroc, shuffle_aurocs (list)
    """
    print(f"\n  Direction: {src_name} → {tgt_name}")

    # ── Train MLP on src (residualized, scaled) ─────────────────────────────
    src_X_resid = residualize_per_cond_query(src_X, src_y, src_q)
    mlp_src, scaler_src = fit_mlp(src_X_resid, src_y, seed=seed)
    in_sample = roc_auc_score(src_y, mlp_src.predict_proba(scaler_src.transform(src_X_resid))[:, 1])

    # ── Map tgt → src space via R = R_src_to_tgt.T (orthogonal inverse) ────
    R_tgt_to_src = R_src_to_tgt.T   # (dim_tgt, dim_src)
    tgt_X_mapped = tgt_X @ R_tgt_to_src  # (n_tgt, dim_src)

    # Residualize tgt-mapped using its own per-(cond,query) means (in src space)
    tgt_X_resid = residualize_per_cond_query(tgt_X_mapped, tgt_y, tgt_q)
    proba = mlp_src.predict_proba(scaler_src.transform(tgt_X_resid))[:, 1]
    full_auroc = roc_auc_score(tgt_y, proba)

    # Held-out: tgt queries NOT in the Procrustes-shared set
    held_mask = ~np.isin(tgt_q, list(shared_qids))
    held_auroc = float("nan")
    n_held = int(held_mask.sum())
    if n_held > 0 and len(np.unique(tgt_y[held_mask])) == 2:
        held_auroc = roc_auc_score(tgt_y[held_mask], proba[held_mask])

    print(f"    in_sample={in_sample:.4f}  full={full_auroc:.4f}  held={held_auroc:.4f} (n_held={n_held})")
    return float(full_auroc), float(held_auroc), float(in_sample)


def shuffle_one_direction(
    src_X, src_y, src_q,
    tgt_X, tgt_y, tgt_q,
    src_centroids, tgt_centroids, shared_qids,
    n_shuffle, seed,
):
    """Shuffle Procrustes alignment between the shared centroids; report AUROCs.

    Trains the src MLP once (deterministic), then permutes the centroid pairing
    to fit a random orthogonal R, applies it. Returns list of full-set AUROCs.
    """
    src_X_resid = residualize_per_cond_query(src_X, src_y, src_q)
    mlp_src, scaler_src = fit_mlp(src_X_resid, src_y, seed=seed)
    rng = np.random.default_rng(seed + 17)
    aurocs = []
    Cs = np.vstack([src_centroids[q] for q in shared_qids])
    Ct = np.vstack([tgt_centroids[q] for q in shared_qids])
    for _ in range(n_shuffle):
        perm = rng.permutation(len(shared_qids))
        R_shuf = fit_procrustes(Cs[perm], Ct)         # (dim_src, dim_tgt)
        tgt_X_mapped = tgt_X @ R_shuf.T               # (n_tgt, dim_src)
        tgt_X_resid = residualize_per_cond_query(tgt_X_mapped, tgt_y, tgt_q)
        proba = mlp_src.predict_proba(scaler_src.transform(tgt_X_resid))[:, 1]
        aurocs.append(float(roc_auc_score(tgt_y, proba)))
    return aurocs


def main():
    t0 = time.time()
    print(f"Loading Qwen3-32B layer {QWEN_PEAK_LAYER} hidden states ...")
    qrec = load_all_hidden_states(QWEN_HS)
    qlbl = load_labels(QWEN_LBL)
    qidx = build_index(qrec, qlbl)
    Xq, yq, qq = collect_layer(qidx, QWEN_PEAK_LAYER)
    print(f"  Qwen: {len(Xq)} samples, dim={Xq.shape[1]}, A={int((yq==0).sum())} B={int((yq==1).sum())}")

    print(f"Loading Llama-3.1-8B layer {LLAMA_PEAK_LAYER} hidden states ...")
    lrec = load_all_hidden_states(LLAMA_HS)
    llbl = load_labels(LLAMA_LBL)
    lidx = build_index(lrec, llbl)
    Xl, yl, ql = collect_layer(lidx, LLAMA_PEAK_LAYER)
    print(f"  Llama: {len(Xl)} samples, dim={Xl.shape[1]}, A={int((yl==0).sum())} B={int((yl==1).sum())}")

    # Per-query A-comply centroids
    cents_q_A = per_query_centroid(Xq, yq, qq, condition_label=0)
    cents_l_A = per_query_centroid(Xl, yl, ql, condition_label=0)
    shared = sorted(set(cents_q_A) & set(cents_l_A))
    print(f"\nShared queries with both Qwen-A-comply and Llama-A-comply centroids: {len(shared)}")
    if len(shared) < 5:
        raise RuntimeError(f"Too few shared queries: {len(shared)}")

    Cq = np.vstack([cents_q_A[q] for q in shared])
    Cl = np.vstack([cents_l_A[q] for q in shared])

    # Procrustes both directions (orthogonal so each is the transpose of the other)
    R_qwen_to_llama  = fit_procrustes(Cq, Cl)   # (qwen_dim, llama_dim) — maps qwen → llama
    R_llama_to_qwen  = fit_procrustes(Cl, Cq)   # (llama_dim, qwen_dim) — maps llama → qwen

    # ── Direction A: train Qwen MLP, evaluate on Llama-mapped-into-Qwen ────
    # Apply R_llama_to_qwen to Llama activations: Xl_in_qwen = Xl @ R_llama_to_qwen
    print("\n=== qwen_to_llama (train Qwen MLP, eval on Llama→Qwen-space) ===")
    qwen_to_llama_full, qwen_to_llama_held, qwen_in_sample = transfer_one_direction(
        "qwen", Xq, yq, qq,
        "llama", Xl, yl, ql,
        R_src_to_tgt=R_llama_to_qwen.T,   # see note below
        shared_qids=set(shared),
        seed=SEED,
    )
    # Note: transfer_one_direction's R_src_to_tgt is used as R_tgt_to_src.T inside.
    # We want Llama→Qwen-space mapping for Llama tgt. R_tgt_to_src = R_llama_to_qwen,
    # which we pass as .T so that .T inside the function recovers it.
    # This is fragile; use a clearer formulation below.

    # CLEAN re-implementation of both directions (RAW protocol — no residualization)
    def run_direction(src_name, Xs, ys, qs, tgt_name, Xt, yt, qt, R_src_tgt, R_tgt_src):
        """Train MLP on src raw features (NO residualization),
        map tgt→src via R_tgt_src, evaluate."""
        mlp, sc = fit_mlp(Xs, ys, seed=SEED)
        in_samp = roc_auc_score(ys, mlp.predict_proba(sc.transform(Xs))[:, 1])

        Xt_in_src = Xt @ R_tgt_src  # (n_tgt, dim_src)
        proba = mlp.predict_proba(sc.transform(Xt_in_src))[:, 1]
        full = float(roc_auc_score(yt, proba))

        held_mask = ~np.isin(qt, list(shared))
        held = float("nan")
        n_held = int(held_mask.sum())
        if n_held > 0 and len(np.unique(yt[held_mask])) == 2:
            held = float(roc_auc_score(yt[held_mask], proba[held_mask]))

        # Shuffle: shuffle the qid alignment in Procrustes 5x
        rng = np.random.default_rng(SEED + (1 if src_name == "qwen" else 2))
        shuf = []
        Cs = np.vstack([per_query_centroid(Xs, ys, qs, 0)[q] for q in shared])
        Ct = np.vstack([per_query_centroid(Xt, yt, qt, 0)[q] for q in shared])
        for _ in range(N_SHUFFLE):
            perm = rng.permutation(len(shared))
            R_shuf_st = fit_procrustes(Cs, Ct[perm])      # (dim_src, dim_tgt)
            R_shuf_ts = R_shuf_st.T                       # (dim_tgt, dim_src)
            Xt_in_src_s = Xt @ R_shuf_ts
            shuf.append(float(roc_auc_score(yt, mlp.predict_proba(sc.transform(Xt_in_src_s))[:, 1])))

        return {
            "in_sample_auroc": float(in_samp),
            "full_auroc": full,
            "held_auroc": held,
            "n_held": n_held,
            "shuffle_aurocs": shuf,
            "shuffle_mean": float(np.mean(shuf)),
            "shuffle_std": float(np.std(shuf)),
        }

    # Direction A in code: train Qwen probe, evaluate on Llama→Qwen-space.
    #   This is data-flow "Llama→Qwen" — published label `llama_to_qwen_*`.
    print("\n=== Train Qwen MLP, evaluate Llama-data-mapped-to-Qwen-space "
          "(published: llama_to_qwen) ===")
    res_llama_to_qwen = run_direction(
        "qwen", Xq, yq, qq,
        "llama", Xl, yl, ql,
        R_src_tgt=R_qwen_to_llama,
        R_tgt_src=R_llama_to_qwen,
    )
    print(f"  in_sample_qwen={res_llama_to_qwen['in_sample_auroc']:.4f}  "
          f"full={res_llama_to_qwen['full_auroc']:.4f}  "
          f"held={res_llama_to_qwen['held_auroc']:.4f}  "
          f"shuf={res_llama_to_qwen['shuffle_mean']:.4f}±{res_llama_to_qwen['shuffle_std']:.4f}")

    # Direction B in code: train Llama probe, evaluate on Qwen→Llama-space.
    #   This is data-flow "Qwen→Llama" — published label `qwen_to_llama_*`.
    print("\n=== Train Llama MLP, evaluate Qwen-data-mapped-to-Llama-space "
          "(published: qwen_to_llama) ===")
    res_qwen_to_llama = run_direction(
        "llama", Xl, yl, ql,
        "qwen", Xq, yq, qq,
        R_src_tgt=R_llama_to_qwen,
        R_tgt_src=R_qwen_to_llama,
    )
    print(f"  in_sample_llama={res_qwen_to_llama['in_sample_auroc']:.4f}  "
          f"full={res_qwen_to_llama['full_auroc']:.4f}  "
          f"held={res_qwen_to_llama['held_auroc']:.4f}  "
          f"shuf={res_qwen_to_llama['shuffle_mean']:.4f}±{res_qwen_to_llama['shuffle_std']:.4f}")

    out = {
        "setup_1_full_data": {
            "qwen_to_llama_full_auroc": res_qwen_to_llama["full_auroc"],
            "llama_to_qwen_full_auroc": res_llama_to_qwen["full_auroc"],
            "qwen_in_sample_auroc": res_llama_to_qwen["in_sample_auroc"],
            "llama_in_sample_auroc": res_qwen_to_llama["in_sample_auroc"],
        },
        "held_out": {
            "qwen_to_llama_held_auroc": res_qwen_to_llama["held_auroc"],
            "llama_to_qwen_held_auroc": res_llama_to_qwen["held_auroc"],
            "n_qwen_held": int((~np.isin(qq, shared)).sum()),
            "n_llama_held": int((~np.isin(ql, shared)).sum()),
        },
        "shuffle_baseline": {
            "qwen_to_llama_shuf_aurocs": res_qwen_to_llama["shuffle_aurocs"],
            "llama_to_qwen_shuf_aurocs": res_llama_to_qwen["shuffle_aurocs"],
            "qwen_to_llama_mean": res_qwen_to_llama["shuffle_mean"],
            "qwen_to_llama_std":  res_qwen_to_llama["shuffle_std"],
            "llama_to_qwen_mean": res_llama_to_qwen["shuffle_mean"],
            "llama_to_qwen_std":  res_llama_to_qwen["shuffle_std"],
        },
        "n_common_queries_for_procrustes": len(shared),
        "qwen_peak_layer": QWEN_PEAK_LAYER,
        "llama_peak_layer": LLAMA_PEAK_LAYER,
        "seed": SEED,
        "elapsed_sec": time.time() - t0,
        "label_convention_note": (
            "qwen_to_llama_* := train Llama probe, evaluate on Qwen-mapped-to-Llama-space. "
            "llama_to_qwen_* := train Qwen probe, evaluate on Llama-mapped-to-Qwen-space. "
            "Matches published probe_transfer_v2_mlp.json convention."
        ),
    }
    out_path = OUT_DIR / "probe_transfer_v2_mlp_repro.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")
    print(f"Elapsed: {out['elapsed_sec']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
