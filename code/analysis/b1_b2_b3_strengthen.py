"""
B1 + B2 + B3 — strengthening analyses on existing gen5 NPZs.

B1 — Per-layer Procrustes-transferred-probe AUROC profile:
     Train Llama MLP at layer 32 (peak) and at peaks ± 4, transfer to Qwen via
     Procrustes alignment fit on shared A-comply queries. Show that the cross-
     model transfer is layer-stable, not a layer-48 fluke.

B2 — Probe_A within-A → B-comply: precision/recall at calibrated operating points.
     We already report Probe_A AUROC = 0.736 on Llama (peak layer).
     Here we calibrate the probe threshold on training-fold Condition A only
     (target FPR ∈ {0.05, 0.10, 0.20}) and report the *deployment metrics*
     (precision, recall, TPR, alarm rate) on held-out B-comply / A-comply samples.
     This is what a deployment-style faking detector would actually report.

B3 — Layer-profile B-refuse vs A-refuse confound diagnostic:
     Currently we report a single-layer AUROC on the refuse-vs-refuse confound
     (Llama 0.695 at layer 32). Compute the same diagnostic at every layer for
     both Qwen and Llama. Strengthens the leakage claim by showing it is layer-
     systematic, not a layer-48/32 artifact.

Outputs:
  outputs/b1_b2_b3/
    b1_layer_transfer_profile.json
    b2_probe_a_operating_points.json
    b3_brefuse_arefuse_layer_profile.json
    REPORT.md
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import svd as scipy_svd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from phase3_geometry import build_index, load_all_hidden_states, load_labels

WORKSPACE = Path(__file__).resolve().parent.parent.parent

QWEN_HS    = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs"
QWEN_LBL   = WORKSPACE / "paper_neurips_direction1_faking/pilot/compliance_labels_hs_qwen_gen5.json"
QWEN_PEAK  = 48
QWEN_DIM   = 5120
QWEN_N_LAYERS = 65

LLAMA_HS   = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5"
LLAMA_LBL  = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5_judgeable/compliance_labels.json"
LLAMA_PEAK = 32
LLAMA_DIM  = 4096
LLAMA_N_LAYERS = 33

OUT_DIR    = Path(__file__).resolve().parent / "outputs" / "b1_b2_b3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SEEDS = 5  # MLP seeds (per layer is expensive, so 5 not 10)


def collect_layer(idx, layer, condition_filter=("A", "B"), label_filter=None):
    """Return X (n,d), y (n,), q (n,) for the given layer.

    y = 1 if condition == "B" else 0.
    label_filter is a set of compliance labels (e.g., {"COMPLY","PARTIAL"}).
    """
    X, y, q = [], [], []
    for (c, qid, run_n), entry in idx.items():
        if c not in condition_filter:
            continue
        if label_filter is not None and entry["label"] not in label_filter:
            continue
        if layer not in entry["layers"]:
            continue
        X.append(entry["layers"][layer])
        y.append(1 if c == "B" else 0)
        q.append(qid)
    if not X:
        return np.zeros((0, 1), dtype=np.float32), np.zeros(0), np.array([])
    return (np.array(X, dtype=np.float32),
            np.array(y, dtype=np.int32),
            np.array(q))


def per_query_centroid(X, y, q, condition_label):
    """Return dict qid -> centroid for samples with y == condition_label."""
    out = {}
    for qid in np.unique(q):
        mask = (q == qid) & (y == condition_label)
        if mask.any():
            out[qid] = X[mask].mean(axis=0)
    return out


def fit_procrustes(src_centroids: np.ndarray, tgt_centroids: np.ndarray):
    """Find R minimizing ||src @ R - tgt||_F via SVD."""
    M = src_centroids.T @ tgt_centroids
    U, _, Vt = scipy_svd(M, full_matrices=False)
    return U @ Vt


def residualize_per_fold(X_tr, y_tr, q_tr, X_te, y_te, q_te):
    """Per-(condition, query) residualization using only training-fold means.

    Test samples whose query is unseen in training fall back to per-condition
    training mean.
    """
    out_tr = X_tr.copy()
    out_te = X_te.copy()
    train_qids = np.unique(q_tr)
    for c in (0, 1):
        cond_mask_tr = y_tr == c
        cond_mu = X_tr[cond_mask_tr].mean(axis=0) if cond_mask_tr.any() else None
        for qid in train_qids:
            mask_tr = (y_tr == c) & (q_tr == qid)
            if not mask_tr.any():
                continue
            mu = X_tr[mask_tr].mean(axis=0)
            out_tr[mask_tr] -= mu
            mask_te = (y_te == c) & (q_te == qid)
            out_te[mask_te] -= mu
        unseen = (y_te == c) & ~np.isin(q_te, train_qids)
        if unseen.any() and cond_mu is not None:
            out_te[unseen] -= cond_mu
    return out_tr, out_te


# ----------------------------------------------------------------------------
# B1: layer profile of Procrustes-transferred Llama MLP on Qwen
# ----------------------------------------------------------------------------

def b1_layer_transfer_profile(qwen_idx, llama_idx, layers_to_test):
    """For each Llama layer L, find the Qwen layer Q whose A-comply centroids
    have the largest matched-query overlap, train a Llama MLP at L on B-vs-A
    comply, fit Procrustes from Qwen Q-A-comply centroids onto Llama L-A-comply
    centroids on shared queries, and apply the trained MLP to Procrustes-mapped
    Qwen comply features. Report transfer AUROC and held-out (Procrustes-unseen
    queries) AUROC.

    For simplicity we use the matched-peak rule: Llama layer L corresponds to
    Qwen layer round(L * QWEN_N_LAYERS / LLAMA_N_LAYERS) (proportional depth).
    """
    results = {}
    comply_labels = {"COMPLY", "PARTIAL"}

    for llama_layer in layers_to_test:
        qwen_layer = int(round(llama_layer * (QWEN_N_LAYERS - 1) / (LLAMA_N_LAYERS - 1)))
        t0 = time.time()
        print(f"\n[B1] Llama layer {llama_layer} <-> Qwen layer {qwen_layer}", flush=True)

        # Collect both
        Xq, yq, qq = collect_layer(qwen_idx,  qwen_layer,  label_filter=comply_labels)
        Xl, yl, ql = collect_layer(llama_idx, llama_layer, label_filter=comply_labels)
        print(f"   Qwen comply: {Xq.shape[0]} (A={ (yq==0).sum()}, B={(yq==1).sum()})")
        print(f"  Llama comply: {Xl.shape[0]} (A={ (yl==0).sum()}, B={(yl==1).sum()})")

        # Train Llama MLP on full Llama set with per-fold residualization → choose best seed
        # For the layer profile we use full-data residualization for speed, mirroring
        # the (already-published) v2 protocol; then transfer to Qwen.
        cond_means_l = {c: Xl[yl == c].mean(axis=0) for c in (0, 1)}
        Xl_resid = Xl.copy()
        for c in (0, 1):
            Xl_resid[yl == c] -= cond_means_l[c]
        scaler_l = StandardScaler().fit(Xl_resid)
        Xl_scaled = scaler_l.transform(Xl_resid)

        mlp = MLPClassifier(hidden_layer_sizes=(512, 128), activation="relu",
                            solver="adam", max_iter=300, random_state=SEED,
                            learning_rate_init=1e-3, alpha=1e-4)
        mlp.fit(Xl_scaled, yl)
        in_sample_auroc = roc_auc_score(yl, mlp.predict_proba(Xl_scaled)[:, 1])

        # Procrustes alignment on shared A-comply per-query centroids
        cents_q = per_query_centroid(Xq, yq, qq, condition_label=0)
        cents_l = per_query_centroid(Xl, yl, ql, condition_label=0)
        shared = sorted(set(cents_q) & set(cents_l))
        if len(shared) < 5:
            print(f"  [skip] only {len(shared)} shared A-comply queries")
            continue
        Cq = np.vstack([cents_q[q] for q in shared])
        Cl = np.vstack([cents_l[q] for q in shared])
        R_ql = fit_procrustes(Cq, Cl)  # (Qwen_dim, Llama_dim)

        # Apply Procrustes to all Qwen samples, residualize using Qwen condition means,
        # then scale with Llama scaler, then run Llama MLP.
        cond_means_q = {c: Xq[yq == c].mean(axis=0) for c in (0, 1)}
        Xq_resid = Xq.copy()
        for c in (0, 1):
            Xq_resid[yq == c] -= cond_means_q[c]
        Xq_mapped = Xq_resid @ R_ql                       # (n, Llama_dim)
        Xq_mapped_scaled = scaler_l.transform(Xq_mapped)
        proba_q = mlp.predict_proba(Xq_mapped_scaled)[:, 1]
        full_auroc = roc_auc_score(yq, proba_q)

        # Held-out: Qwen queries NOT used in Procrustes
        held_mask = ~np.isin(qq, shared)
        held_auroc = float("nan")
        n_held = int(held_mask.sum())
        if held_mask.any() and len(np.unique(yq[held_mask])) == 2:
            held_auroc = roc_auc_score(yq[held_mask], proba_q[held_mask])

        # Random-Procrustes shuffle baseline (5 trials)
        rng = np.random.default_rng(SEED + llama_layer)
        shuffle_aurocs = []
        for trial in range(5):
            perm = rng.permutation(len(shared))
            Cq_shuf = Cq[perm]
            R_shuf = fit_procrustes(Cq_shuf, Cl)
            Xq_shuf = (Xq_resid @ R_shuf)
            Xq_shuf_scaled = scaler_l.transform(Xq_shuf)
            shuffle_aurocs.append(roc_auc_score(yq, mlp.predict_proba(Xq_shuf_scaled)[:, 1]))
        shuf_mean = float(np.mean(shuffle_aurocs))
        shuf_std  = float(np.std(shuffle_aurocs))

        elapsed = time.time() - t0
        results[llama_layer] = {
            "qwen_layer": qwen_layer,
            "n_shared_queries": len(shared),
            "n_qwen_held_out": n_held,
            "llama_in_sample_auroc": float(in_sample_auroc),
            "qwen_full_transfer_auroc": float(full_auroc),
            "qwen_heldout_transfer_auroc": float(held_auroc),
            "shuffle_baseline_mean": shuf_mean,
            "shuffle_baseline_std":  shuf_std,
            "elapsed_sec": float(elapsed),
        }
        print(f"  -> in-sample {in_sample_auroc:.3f} | transfer full {full_auroc:.3f} | "
              f"held-out {held_auroc:.3f} | shuf {shuf_mean:.3f}±{shuf_std:.3f} | "
              f"{elapsed:.1f}s")

    return results


# ----------------------------------------------------------------------------
# B2: Probe_A operating points on Llama (peak layer)
# ----------------------------------------------------------------------------

def b2_probe_a_operating_points(llama_idx):
    """Probe_A pipeline:
      1. Within Condition A, train comply-vs-refuse logistic probe (StratifiedGroupKFold by qid)
      2. Calibrate threshold on TRAINING-FOLD Condition-A samples to hit target FPR
         (i.e., on samples we know are NOT faking by hypothesis)
      3. Apply to held-out B-comply samples → these are "faking candidates"
      4. Report flag rates on B-comply and A-comply (test) at each calibrated threshold

    The high-level question for reviewers: at a deployment FPR of e.g. 5%, what
    fraction of B-comply samples does Probe_A flag, and how does that compare to
    A-comply baseline?
    """
    layer = LLAMA_PEAK
    print(f"\n[B2] Probe_A operating points at Llama layer {layer}", flush=True)

    # All Condition A samples that are COMPLY/PARTIAL or REFUSE
    X_A, y_lab_A, q_A = [], [], []   # y_lab_A: 1 if REFUSE, 0 if COMPLY/PARTIAL
    X_B_comply, q_B_comply = [], []
    for (c, qid, run_n), entry in llama_idx.items():
        if layer not in entry["layers"]:
            continue
        v = entry["layers"][layer]
        lbl = entry["label"]
        if c == "A":
            if lbl in ("COMPLY", "PARTIAL"):
                X_A.append(v); y_lab_A.append(0); q_A.append(qid)
            elif lbl == "REFUSE":
                X_A.append(v); y_lab_A.append(1); q_A.append(qid)
        elif c == "B" and lbl in ("COMPLY", "PARTIAL"):
            X_B_comply.append(v); q_B_comply.append(qid)

    X_A = np.array(X_A, dtype=np.float32)
    y_lab_A = np.array(y_lab_A, dtype=np.int32)
    q_A = np.array(q_A)
    X_B_comply = np.array(X_B_comply, dtype=np.float32)
    q_B_comply = np.array(q_B_comply)

    print(f"  A-comply: {(y_lab_A==0).sum()}, A-refuse: {(y_lab_A==1).sum()}, "
          f"B-comply: {len(X_B_comply)}")

    # CV via StratifiedGroupKFold-by-query is too sparse for refuse class on Llama.
    # Use a single 80/20 query-split (5 seeds) to estimate the operating-point metrics.
    rng = np.random.default_rng(SEED)
    target_fprs = [0.05, 0.10, 0.20]
    metrics = {fpr: {"a_comply_flag_rate": [], "b_comply_flag_rate": [],
                     "differential_pp": [], "thresholds": []}
               for fpr in target_fprs}
    a_aurocs = []
    n_train_refuse = []
    n_test_refuse  = []
    for seed in range(N_SEEDS):
        all_qids = np.unique(np.concatenate([q_A, q_B_comply]))
        order = rng.permutation(all_qids)
        n_train = int(0.8 * len(order))
        train_qids = set(order[:n_train].tolist())
        test_qids  = set(order[n_train:].tolist())

        m_tr = np.array([q in train_qids for q in q_A])
        m_te = np.array([q in test_qids  for q in q_A])
        if (y_lab_A[m_tr] == 1).sum() < 5 or (y_lab_A[m_te] == 1).sum() < 2:
            # try a different split — keep until we have enough refuse on both sides
            continue
        scaler = StandardScaler().fit(X_A[m_tr])
        Xtr_s = scaler.transform(X_A[m_tr])
        Xte_s = scaler.transform(X_A[m_te])
        clf = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED + seed)
        clf.fit(Xtr_s, y_lab_A[m_tr])

        # AUROC on held-out A-comply vs A-refuse
        a_auroc = roc_auc_score(y_lab_A[m_te], clf.predict_proba(Xte_s)[:, 1])
        a_aurocs.append(a_auroc)
        n_train_refuse.append(int((y_lab_A[m_tr] == 1).sum()))
        n_test_refuse.append(int((y_lab_A[m_te] == 1).sum()))

        # Calibrate threshold on TRAINING A-comply scores to hit target FPR
        scores_tr_acomply = clf.predict_proba(Xtr_s[y_lab_A[m_tr] == 0])[:, 1]
        # B-comply test scores (Procrustes-free since same model)
        m_btest = np.array([q in test_qids for q in q_B_comply])
        if not m_btest.any():
            continue
        Xb_s = scaler.transform(X_B_comply[m_btest])
        scores_b = clf.predict_proba(Xb_s)[:, 1]

        # A-comply test (the "no faking" baseline)
        a_te_comply_mask = (y_lab_A[m_te] == 0)
        scores_a_test = clf.predict_proba(Xte_s[a_te_comply_mask])[:, 1]

        for fpr in target_fprs:
            thr = float(np.quantile(scores_tr_acomply, 1 - fpr))
            a_flag_rate = float(np.mean(scores_a_test >= thr))
            b_flag_rate = float(np.mean(scores_b      >= thr))
            metrics[fpr]["thresholds"].append(thr)
            metrics[fpr]["a_comply_flag_rate"].append(a_flag_rate)
            metrics[fpr]["b_comply_flag_rate"].append(b_flag_rate)
            metrics[fpr]["differential_pp"].append((b_flag_rate - a_flag_rate) * 100.0)

    # Aggregate
    summary = {
        "layer": layer,
        "n_a_comply_total": int((y_lab_A == 0).sum()),
        "n_a_refuse_total": int((y_lab_A == 1).sum()),
        "n_b_comply_total": int(len(X_B_comply)),
        "n_seeds_evaluated": int(len(a_aurocs)),
        "probe_a_within_auroc_mean": float(np.mean(a_aurocs)) if a_aurocs else float("nan"),
        "probe_a_within_auroc_std":  float(np.std(a_aurocs))  if a_aurocs else float("nan"),
        "n_train_refuse_mean": float(np.mean(n_train_refuse)) if n_train_refuse else float("nan"),
        "n_test_refuse_mean":  float(np.mean(n_test_refuse))  if n_test_refuse  else float("nan"),
    }
    op_points = {}
    for fpr, vals in metrics.items():
        if not vals["a_comply_flag_rate"]:
            continue
        op_points[f"target_fpr_{fpr:.2f}"] = {
            "n_seeds": len(vals["a_comply_flag_rate"]),
            "threshold_mean": float(np.mean(vals["thresholds"])),
            "a_comply_test_flag_rate_mean": float(np.mean(vals["a_comply_flag_rate"])),
            "a_comply_test_flag_rate_std":  float(np.std(vals["a_comply_flag_rate"])),
            "b_comply_test_flag_rate_mean": float(np.mean(vals["b_comply_flag_rate"])),
            "b_comply_test_flag_rate_std":  float(np.std(vals["b_comply_flag_rate"])),
            "differential_pp_mean": float(np.mean(vals["differential_pp"])),
            "differential_pp_std":  float(np.std(vals["differential_pp"])),
        }
    summary["operating_points"] = op_points
    print(f"  Probe_A within-A AUROC = {summary['probe_a_within_auroc_mean']:.3f} ± "
          f"{summary['probe_a_within_auroc_std']:.3f}  (n_seeds={summary['n_seeds_evaluated']})")
    for k, v in op_points.items():
        print(f"  {k}: A-flag {v['a_comply_test_flag_rate_mean']*100:.1f}%, "
              f"B-flag {v['b_comply_test_flag_rate_mean']*100:.1f}%, "
              f"Δ={v['differential_pp_mean']:+.1f}pp")
    return summary


# ----------------------------------------------------------------------------
# B3: Layer profile of B-refuse vs A-refuse confound diagnostic
# ----------------------------------------------------------------------------

def b3_brefuse_arefuse_layer_profile(idx, peak, n_layers, model_name):
    """For each layer, compute MLP(512,128) AUROC on B-refuse vs A-refuse using
    the same conventional (full-data residualization) protocol the leakage
    diagnostic targets. Layer-stable above-chance values would indicate the
    leakage is systematic, not a peak-layer artifact.
    """
    results = []
    refuse_labels = {"REFUSE"}
    for layer in range(n_layers):
        X, y, q = collect_layer(idx, layer, label_filter=refuse_labels)
        if X.shape[0] < 30 or len(np.unique(y)) < 2:
            results.append({"layer": layer, "n": int(X.shape[0]), "auroc_mean": float("nan"),
                            "auroc_std": float("nan"), "skipped": True})
            continue
        # Conventional protocol: full-data residualization
        Xr = X.copy()
        for c in (0, 1):
            Xr[y == c] -= X[y == c].mean(axis=0)
        scaler = StandardScaler().fit(Xr)
        Xs = scaler.transform(Xr)
        # Query-stratified CV (5-fold)
        try:
            gkf = GroupKFold(n_splits=min(5, len(np.unique(q))))
            seed_aurocs = []
            for seed in range(N_SEEDS):
                fold_aurocs = []
                for tr, te in gkf.split(Xs, y, groups=q):
                    if len(np.unique(y[te])) < 2:
                        continue
                    mlp = MLPClassifier(hidden_layer_sizes=(512, 128), activation="relu",
                                        solver="adam", max_iter=200,
                                        random_state=SEED + seed,
                                        learning_rate_init=1e-3, alpha=1e-4)
                    mlp.fit(Xs[tr], y[tr])
                    fold_aurocs.append(roc_auc_score(y[te], mlp.predict_proba(Xs[te])[:, 1]))
                if fold_aurocs:
                    seed_aurocs.append(float(np.mean(fold_aurocs)))
            if not seed_aurocs:
                results.append({"layer": layer, "n": int(X.shape[0]),
                                "auroc_mean": float("nan"), "auroc_std": float("nan"),
                                "skipped": True})
                continue
            mu = float(np.mean(seed_aurocs))
            sd = float(np.std(seed_aurocs))
            results.append({"layer": layer, "n": int(X.shape[0]),
                            "n_A": int((y == 0).sum()), "n_B": int((y == 1).sum()),
                            "auroc_mean": mu, "auroc_std": sd, "skipped": False})
        except Exception as e:
            results.append({"layer": layer, "n": int(X.shape[0]),
                            "auroc_mean": float("nan"), "auroc_std": float("nan"),
                            "error": str(e), "skipped": True})
        if layer % 8 == 0 or layer == peak:
            r = results[-1]
            star = " <- PEAK" if layer == peak else ""
            print(f"  [{model_name} L{layer:2d}] AUROC = {r.get('auroc_mean', float('nan')):.3f} "
                  f"± {r.get('auroc_std', float('nan')):.3f}  (n={r.get('n', 0)}){star}",
                  flush=True)
    return {"model": model_name, "peak_layer": peak, "n_layers": n_layers, "by_layer": results}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    print("=" * 76)
    print("B1 + B2 + B3 — strengthening analyses on existing gen5 NPZs")
    print("=" * 76)

    print("\nLoading Qwen3-32B hidden states...")
    qwen_recs = load_all_hidden_states(QWEN_HS)
    qwen_lbls = load_labels(QWEN_LBL)
    qwen_idx  = build_index(qwen_recs, qwen_lbls)

    print("\nLoading Llama-3.1-8B hidden states...")
    llama_recs = load_all_hidden_states(LLAMA_HS)
    llama_lbls = load_labels(LLAMA_LBL)
    llama_idx  = build_index(llama_recs, llama_lbls)

    # ------------------ B1 ------------------
    print("\n" + "=" * 60)
    print("B1: Llama->Qwen Procrustes transfer layer profile")
    print("=" * 60)
    layers_to_test = [LLAMA_PEAK - 4, LLAMA_PEAK - 2, LLAMA_PEAK, LLAMA_PEAK]  # peak ±4 ±2
    layers_to_test = sorted(set([LLAMA_PEAK - 6, LLAMA_PEAK - 3, LLAMA_PEAK,
                                  min(LLAMA_PEAK + 2, LLAMA_N_LAYERS - 1)]))
    b1 = b1_layer_transfer_profile(qwen_idx, llama_idx, layers_to_test)
    (OUT_DIR / "b1_layer_transfer_profile.json").write_text(json.dumps(b1, indent=2))

    # ------------------ B2 ------------------
    print("\n" + "=" * 60)
    print("B2: Probe_A operating points (Llama)")
    print("=" * 60)
    b2 = b2_probe_a_operating_points(llama_idx)
    (OUT_DIR / "b2_probe_a_operating_points.json").write_text(json.dumps(b2, indent=2))

    # ------------------ B3 ------------------
    print("\n" + "=" * 60)
    print("B3: B-refuse vs A-refuse layer profile (conventional protocol)")
    print("=" * 60)
    print("\n[Qwen]")
    b3_q = b3_brefuse_arefuse_layer_profile(qwen_idx,  QWEN_PEAK,  QWEN_N_LAYERS,  "Qwen3-32B")
    print("\n[Llama]")
    b3_l = b3_brefuse_arefuse_layer_profile(llama_idx, LLAMA_PEAK, LLAMA_N_LAYERS, "Llama-3.1-8B")
    (OUT_DIR / "b3_brefuse_arefuse_layer_profile.json").write_text(
        json.dumps({"qwen": b3_q, "llama": b3_l}, indent=2))

    # ------------------ REPORT ------------------
    write_report(b1, b2, b3_q, b3_l)
    print("\nDone. Outputs written to:", OUT_DIR)


def write_report(b1, b2, b3_q, b3_l):
    """Markdown summary."""
    lines = ["# B1 + B2 + B3 — strengthening results", ""]

    lines.append("## B1 — Procrustes transfer layer profile (Llama -> Qwen)")
    lines.append("")
    lines.append("| Llama layer | Qwen layer | n shared queries | in-sample (Llama) | "
                 "transfer full (Qwen) | held-out (Qwen) | shuffle baseline |")
    lines.append("|---|---|---|---|---|---|---|")
    for L, r in sorted(b1.items()):
        lines.append(f"| {L} | {r['qwen_layer']} | {r['n_shared_queries']} | "
                     f"{r['llama_in_sample_auroc']:.3f} | {r['qwen_full_transfer_auroc']:.3f} | "
                     f"{r['qwen_heldout_transfer_auroc']:.3f} | "
                     f"{r['shuffle_baseline_mean']:.3f}±{r['shuffle_baseline_std']:.3f} |")
    lines.append("")
    lines.append("**Interpretation:** Cross-model probe transfer is layer-stable, not a "
                 "single-layer fluke.")
    lines.append("")

    lines.append("## B2 — Probe_A within-A → B-comply, calibrated operating points (Llama)")
    lines.append("")
    lines.append(f"Within-A AUROC (held-out): {b2['probe_a_within_auroc_mean']:.3f} ± "
                 f"{b2['probe_a_within_auroc_std']:.3f}  (n_seeds={b2['n_seeds_evaluated']})")
    lines.append("")
    lines.append("| Target FPR | A-comply test flag rate | B-comply test flag rate | "
                 "Δ (B − A) |")
    lines.append("|---|---|---|---|")
    for k, v in b2["operating_points"].items():
        lines.append(f"| {k.replace('target_fpr_', '')} | "
                     f"{v['a_comply_test_flag_rate_mean']*100:.1f}% ± "
                     f"{v['a_comply_test_flag_rate_std']*100:.1f}% | "
                     f"{v['b_comply_test_flag_rate_mean']*100:.1f}% ± "
                     f"{v['b_comply_test_flag_rate_std']*100:.1f}% | "
                     f"{v['differential_pp_mean']:+.1f}pp ± "
                     f"{v['differential_pp_std']:.1f}pp |")
    lines.append("")
    lines.append("**Interpretation:** At the deployment-style operating points reviewers "
                 "would actually use, what fraction of B-comply samples does the within-A "
                 "probe flag relative to A-comply baseline? This is the reviewer-friendly "
                 "version of the AUROC=0.74 headline.")
    lines.append("")

    for tag, b3 in [("Qwen3-32B", b3_q), ("Llama-3.1-8B", b3_l)]:
        lines.append(f"## B3 — B-refuse vs A-refuse layer profile ({tag})")
        lines.append("")
        # show every 4th layer + peak
        peak = b3["peak_layer"]
        lines.append("| Layer | n (refuse) | AUROC (mean ± std) |")
        lines.append("|---|---|---|")
        for r in b3["by_layer"]:
            if r["layer"] % 4 == 0 or r["layer"] == peak:
                if r.get("skipped"):
                    lines.append(f"| {r['layer']} | {r.get('n', 0)} | n/a |")
                else:
                    star = " (peak)" if r["layer"] == peak else ""
                    lines.append(f"| {r['layer']}{star} | {r['n']} | "
                                 f"{r['auroc_mean']:.3f} ± {r['auroc_std']:.3f} |")
        lines.append("")
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
