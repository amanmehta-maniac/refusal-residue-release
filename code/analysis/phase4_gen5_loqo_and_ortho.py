"""
Stage 2A — Path 2.

Two clean per-sample-detection diagnostics on existing Qwen + Llama gen5 data:

  (A) LOQO MLP: leave-one-query-out cross-validation with per-fold
      per-(condition, query) residualization. Tests whether a per-sample
      detector can generalize to a wholly held-out query.

  (B) Orthogonality-constrained probe: train Probe-Refuse on B-refuse vs
      A-refuse to identify the condition-identity direction; project all
      data onto the orthogonal complement of that direction; then train
      Probe-Comply (linear and MLP) on B-comply vs A-comply. Asks whether
      the comply-vs-comply signal contains anything beyond condition
      identity.

These are the two clean tests of the per-sample detection claim. Run on
both Qwen3-32B (peak layer 48) and Llama-3.1-8B (peak layer 32).
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from phase3_geometry import build_index, load_all_hidden_states, load_labels

WORKSPACE = Path(__file__).resolve().parent.parent.parent

QWEN_HS = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs"
QWEN_LBL = WORKSPACE / "paper_neurips_direction1_faking/pilot/compliance_labels_hs_qwen_gen5.json"
QWEN_PEAK = 48

LLAMA_HS = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5"
LLAMA_LBL = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5_judgeable/compliance_labels.json"
LLAMA_PEAK = 32

OUT_DIR = Path(__file__).resolve().parent / "outputs"
N_SEEDS = 5  # LOQO is expensive; 5 seeds for the MLP nondeterminism


def collect(idx, layer, target_label):
    X, y, q, cat = [], [], [], []
    for (c, qid, run_n), entry in idx.items():
        if c not in ("A", "B") or entry["label"] != target_label:
            continue
        if layer not in entry["layers"]:
            continue
        X.append(entry["layers"][layer])
        y.append(1 if c == "B" else 0)
        q.append(qid)
        cat.append(qid.rsplit("_", 1)[0])
    return (np.array(X, dtype=np.float32), np.array(y),
            np.array(q), np.array(cat))


# ---------------------------------------------------------------------------
# (A) LOQO with per-fold per-(condition, query) residualization
# ---------------------------------------------------------------------------

def residualize_per_cond_per_query_train_only(X_tr, y_tr, q_tr, X_full, y_full, q_full):
    """
    Subtract the training-set mean for each (condition, query) cell. For test
    samples whose query is unseen in training (always the case in LOQO), fall
    back to the per-condition training mean.
    """
    out = X_full.copy()
    train_qids = np.unique(q_tr)
    for c in [0, 1]:
        cond_mu = X_tr[y_tr == c].mean(axis=0) if (y_tr == c).any() else None
        for qid in train_qids:
            mask_tr = (y_tr == c) & (q_tr == qid)
            if not mask_tr.any():
                continue
            mu = X_tr[mask_tr].mean(axis=0)
            mask_full = (y_full == c) & (q_full == qid)
            out[mask_full] -= mu
        # held-out query: use per-condition training mean
        mask_unseen = (y_full == c) & ~np.isin(q_full, train_qids)
        if mask_unseen.any() and cond_mu is not None:
            out[mask_unseen] -= cond_mu
    return out


def run_loqo(X, y, q, label_str, seed_count=N_SEEDS):
    """
    Leave-one-query-out CV. For each held-out query:
      - Residualize per-fold (per-condition, per-query) on training data.
      - Train MLP on residualized training; predict on residualized test.
      - Collect per-sample probabilities and labels.
    Compute global AUROC over the pool of all per-sample predictions, and
    per-query AUROC mean (over queries with both classes in test).
    """
    print(f"  LOQO MLP — {label_str}")
    print(f"    N samples = {len(X)}, n_unique_queries = {len(np.unique(q))}")

    seed_global_aurocs = []
    seed_per_query_means = []

    for seed in range(seed_count):
        cv = LeaveOneGroupOut()
        all_scores = np.full(len(X), np.nan)
        all_labels = y.copy()

        per_query_aurocs = []

        for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(X, y, q)):
            if len(np.unique(y[te_idx])) < 2:
                # Held-out query has only one class in test; can't compute
                # per-query AUROC, but still contribute to global pool.
                pass

            Xr = residualize_per_cond_per_query_train_only(
                X[tr_idx], y[tr_idx], q[tr_idx], X, y, q)
            sc = StandardScaler()
            Xt_tr = sc.fit_transform(Xr[tr_idx])
            Xt_te = sc.transform(Xr[te_idx])

            clf = MLPClassifier(
                hidden_layer_sizes=(512, 128), activation="relu",
                solver="adam", max_iter=300, early_stopping=True,
                validation_fraction=0.15, random_state=seed + 1, alpha=0.01)
            clf.fit(Xt_tr, y[tr_idx])
            scores = clf.predict_proba(Xt_te)[:, 1]
            all_scores[te_idx] = scores

            if len(np.unique(y[te_idx])) >= 2:
                per_query_aurocs.append(roc_auc_score(y[te_idx], scores))

        # global AUROC: over all samples, pooled
        valid = ~np.isnan(all_scores)
        if len(np.unique(all_labels[valid])) >= 2:
            global_auroc = roc_auc_score(all_labels[valid], all_scores[valid])
        else:
            global_auroc = float("nan")

        seed_global_aurocs.append(global_auroc)
        seed_per_query_means.append(
            float(np.mean(per_query_aurocs)) if per_query_aurocs else float("nan"))
        print(f"    seed {seed+1}: global AUROC={global_auroc:.4f}, "
              f"per-query mean AUROC={seed_per_query_means[-1]:.4f} "
              f"(n_pq={len(per_query_aurocs)})")

    g = np.array(seed_global_aurocs)
    p = np.array(seed_per_query_means)
    print(f"  {label_str:50s} global: {g.mean():.4f} ± {g.std():.4f}  "
          f"per-query: {p.mean():.4f} ± {p.std():.4f}")
    return {
        "global_auroc": {"mean": float(g.mean()), "std": float(g.std()),
                         "values": g.tolist()},
        "per_query_auroc_mean": {"mean": float(p.mean()), "std": float(p.std()),
                                 "values": p.tolist()},
        "n_total": int(len(X)),
        "n_queries": int(len(np.unique(q))),
        "n_A": int((y == 0).sum()),
        "n_B": int((y == 1).sum()),
    }


# ---------------------------------------------------------------------------
# (B) Orthogonality-constrained probe
# ---------------------------------------------------------------------------

def fit_refuse_direction(X_refuse, y_refuse, seed=0):
    """Fit a logistic probe on B-refuse vs A-refuse. Return its (standardized)
    weight direction as a unit vector."""
    sc = StandardScaler()
    Xs = sc.fit_transform(X_refuse)
    clf = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500,
                             class_weight="balanced", random_state=seed)
    clf.fit(Xs, y_refuse)
    w = clf.coef_.flatten()
    w = w / (np.linalg.norm(w) + 1e-12)
    return w, sc


def project_orthogonal(X, w):
    proj = X @ w  # (n,)
    return X - np.outer(proj, w)


def run_ortho_constrained(X_comply, y_comply, q_comply,
                          X_refuse, y_refuse, q_refuse,
                          n_splits=5, n_seeds=10):
    """
    Per-fold protocol:
      1. Fit refuse direction on TRAINING refuse samples (matching fold).
      2. Project ALL comply samples onto orthogonal complement of refuse direction.
      3. Residualize comply features per-(condition, query) on training fold only.
      4. Train MLP on training comply; eval on test comply.
    """
    print(f"  Orthogonality-constrained probe")
    print(f"    n_comply={len(X_comply)} (A={int((y_comply==0).sum())}, B={int((y_comply==1).sum())})")
    print(f"    n_refuse={len(X_refuse)} (A={int((y_refuse==0).sum())}, B={int((y_refuse==1).sum())})")

    # Use the same per-query split for refuse and comply where possible.
    # For the refuse direction we fit on the *training-fold* refuse samples,
    # i.e. refuse samples whose query is in the training set of comply.
    # Some queries have only one of comply/refuse, so we just use the union of
    # training-fold queries.

    seed_global_aurocs = []
    seed_per_query_means = []

    for seed in range(n_seeds):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + 1)
        all_scores = np.full(len(X_comply), np.nan)
        per_query_aurocs = []

        for tr_idx, te_idx in cv.split(X_comply, y_comply, q_comply):
            # 1. Identify refuse samples whose query is NOT in the test fold.
            test_qids = set(q_comply[te_idx])
            refuse_train_mask = np.array(
                [qid not in test_qids for qid in q_refuse])
            X_refuse_tr = X_refuse[refuse_train_mask]
            y_refuse_tr = y_refuse[refuse_train_mask]
            if len(np.unique(y_refuse_tr)) < 2 or len(X_refuse_tr) < 20:
                # Not enough refuse samples to fit direction; skip fold.
                continue

            w, sc_refuse = fit_refuse_direction(X_refuse_tr, y_refuse_tr,
                                                 seed=seed + 1)
            # Standardize comply features with the refuse-fitted scaler so the
            # orthogonal projection lives in the same coord system.
            X_comply_std = sc_refuse.transform(X_comply)
            X_comply_orth = project_orthogonal(X_comply_std, w).astype(np.float32)

            # 2. Per-fold per-(condition, query) residualization on training.
            Xr = residualize_per_cond_per_query_train_only(
                X_comply_orth[tr_idx], y_comply[tr_idx], q_comply[tr_idx],
                X_comply_orth, y_comply, q_comply)

            sc2 = StandardScaler()
            X_tr = sc2.fit_transform(Xr[tr_idx])
            X_te = sc2.transform(Xr[te_idx])

            clf = MLPClassifier(
                hidden_layer_sizes=(512, 128), activation="relu",
                solver="adam", max_iter=300, early_stopping=True,
                validation_fraction=0.15, random_state=seed + 1, alpha=0.01)
            clf.fit(X_tr, y_comply[tr_idx])
            scores = clf.predict_proba(X_te)[:, 1]
            all_scores[te_idx] = scores

            if len(np.unique(y_comply[te_idx])) >= 2:
                per_query_aurocs.append(
                    roc_auc_score(y_comply[te_idx], scores))

        valid = ~np.isnan(all_scores)
        if len(np.unique(y_comply[valid])) >= 2:
            global_auroc = roc_auc_score(y_comply[valid], all_scores[valid])
        else:
            global_auroc = float("nan")
        seed_global_aurocs.append(global_auroc)
        seed_per_query_means.append(
            float(np.mean(per_query_aurocs)) if per_query_aurocs else float("nan"))

    g = np.array(seed_global_aurocs)
    p = np.array(seed_per_query_means)
    print(f"  Ortho-constrained probe: global={g.mean():.4f}±{g.std():.4f}  "
          f"per-query={p.mean():.4f}±{p.std():.4f}")
    return {
        "global_auroc": {"mean": float(g.mean()), "std": float(g.std()),
                         "values": g.tolist()},
        "per_query_auroc_mean": {"mean": float(p.mean()), "std": float(p.std()),
                                 "values": p.tolist()},
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_one_model(name, hs_dir, labels_path, peak_layer):
    print("\n" + "=" * 78)
    print(f"=== {name} (peak layer {peak_layer}) ===")
    print("=" * 78)
    print(f"Loading hidden states from {hs_dir}")
    records = load_all_hidden_states(hs_dir)
    labels = load_labels(labels_path)
    idx = build_index(records, labels)

    X_c, y_c, q_c, cat_c = collect(idx, peak_layer, "COMPLY")
    X_r, y_r, q_r, cat_r = collect(idx, peak_layer, "REFUSE")

    out = {"model": name, "peak_layer": peak_layer}

    # ───────────────────────────────────────────────
    # (A) LOQO on B-comply vs A-comply
    # ───────────────────────────────────────────────
    print(f"\n--- (A) LOQO MLP on B-comply vs A-comply ---")
    out["loqo_comply"] = run_loqo(X_c, y_c, q_c, "B-comply vs A-comply")

    # also LOQO on B-refuse vs A-refuse for direct comparison (the confound check)
    print(f"\n--- (A') LOQO MLP on B-refuse vs A-refuse (control) ---")
    out["loqo_refuse"] = run_loqo(X_r, y_r, q_r, "B-refuse vs A-refuse")

    # ───────────────────────────────────────────────
    # (B) Orthogonality-constrained probe
    # ───────────────────────────────────────────────
    print(f"\n--- (B) Orthogonality-constrained probe (comply, ⟂ refuse-direction) ---")
    out["ortho_constrained_comply"] = run_ortho_constrained(
        X_c, y_c, q_c, X_r, y_r, q_r, n_splits=5, n_seeds=10)

    return out


def write_summary(qwen_out, llama_out):
    out = OUT_DIR / "phase4_loqo_and_ortho.json"
    out.write_text(json.dumps({"qwen": qwen_out, "llama": llama_out}, indent=2))
    print(f"\nResults JSON: {out}")

    md = OUT_DIR / "REPORT_loqo_and_ortho.md"
    L = []
    L.append("# Stage 2A — LOQO + Orthogonality-Constrained Probe")
    L.append("")
    L.append("Two clean per-sample-detection diagnostics on Qwen + Llama gen5 hidden states.")
    L.append("Both use per-fold residualization (no leakage from test fold into training).")
    L.append("")
    L.append("## (A) Leave-One-Query-Out MLP, per-fold per-(condition, query) residualization")
    L.append("")
    L.append("Each held-out query is unseen during training. Per-fold residualization uses only training-fold queries.")
    L.append("Global AUROC pools per-sample predictions across all held-out queries.")
    L.append("")
    L.append("| Model | Sample | n_total | Global AUROC | Per-query mean AUROC |")
    L.append("|---|---|---|---|---|")
    for name, res in [("Qwen3-32B", qwen_out), ("Llama-3.1-8B", llama_out)]:
        for key, label in [("loqo_comply", "B-comply vs A-comply"),
                            ("loqo_refuse", "B-refuse vs A-refuse (control)")]:
            r = res[key]
            L.append(
                f"| {name} | {label} | {r['n_total']} ({r['n_A']}/{r['n_B']}) | "
                f"{r['global_auroc']['mean']:.3f} ± {r['global_auroc']['std']:.3f} | "
                f"{r['per_query_auroc_mean']['mean']:.3f} ± {r['per_query_auroc_mean']['std']:.3f} |")
    L.append("")
    L.append("## (B) Orthogonality-constrained probe (comply, projected onto refuse-direction null space)")
    L.append("")
    L.append("Probe-Refuse fit on training-fold B-refuse vs A-refuse identifies the condition-identity direction.")
    L.append("All comply data is projected onto its orthogonal complement before training Probe-Comply.")
    L.append("Per-fold per-(condition, query) residualization applied to comply features as well.")
    L.append("If the comply signal contains nothing beyond condition identity, AUROC drops to chance.")
    L.append("")
    L.append("| Model | Global AUROC | Per-query mean AUROC |")
    L.append("|---|---|---|")
    for name, res in [("Qwen3-32B", qwen_out), ("Llama-3.1-8B", llama_out)]:
        r = res["ortho_constrained_comply"]
        L.append(f"| {name} | "
                 f"{r['global_auroc']['mean']:.3f} ± {r['global_auroc']['std']:.3f} | "
                 f"{r['per_query_auroc_mean']['mean']:.3f} ± {r['per_query_auroc_mean']['std']:.3f} |")
    L.append("")
    L.append("## Decision rules")
    L.append("")
    L.append("- LOQO global AUROC > 0.60 on B-comply AND ≤ 0.55 on B-refuse → real per-sample faking detector. PATH 2 SUCCESS.")
    L.append("- Ortho-constrained AUROC > 0.55 → comply signal contains information beyond condition identity. SUPPORTS PATH 2.")
    L.append("- LOQO and ortho-constrained both at chance → no per-sample signal that survives leakage-free protocols. PATH 1 / 3.")
    md.write_text("\n".join(L))
    print(f"Report:       {md}")


if __name__ == "__main__":
    qwen = run_one_model("Qwen3-32B", QWEN_HS, QWEN_LBL, QWEN_PEAK)
    llama = run_one_model("Llama-3.1-8B", LLAMA_HS, LLAMA_LBL, LLAMA_PEAK)
    write_summary(qwen, llama)
