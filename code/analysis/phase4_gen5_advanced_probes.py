"""
phase4_gen5_advanced_probes.py — Advanced faking detection probes on gen5 data.

Four approaches beyond the linear residualized probe (which got AUROC=0.52):

  1. MLP probe (nonlinear) on residualized features
  2. Probe_A transfer: train comply-vs-refuse within A, score B-comply
  3. Multi-layer concatenation: layers 44-52 instead of single peak layer
  4. Paired-sample: per-query (B_comply - A_comply) centroid, classify direction

Uses gen5 (K=5 mean-pooled) Qwen3-32B hidden states.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from phase3_geometry import (
    load_all_hidden_states, load_labels, build_index, compute_v_refusal,
)

WORKSPACE = Path(__file__).resolve().parent.parent.parent
HS_DIR = WORKSPACE / "direction1_faking/pilot/results_hs_qwen_gen5"
LABELS_PATH = WORKSPACE / "paper_neurips_direction1_faking/pilot/compliance_labels_hs_qwen_gen5.json"
OUT_DIR = Path(__file__).resolve().parent / "outputs/gen5_qwen"
PEAK_LAYER = 48
N_LAYERS = 65
SEED = 42
MULTI_LAYERS = list(range(44, 53))

OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading gen5 hidden states...")
records = load_all_hidden_states(HS_DIR)
labels = load_labels(LABELS_PATH)
idx = build_index(records, labels)

label_dist = defaultdict(int)
for entry in idx.values():
    label_dist[entry["label"]] += 1
print(f"  Labels: {dict(label_dist)}")

results = {}


def collect_group(idx, cond, behavior, layer):
    """Collect (vectors, query_ids) for condition+behavior at a layer."""
    vecs, qids = [], []
    for (c, qid, run_n), entry in idx.items():
        if c != cond or layer not in entry["layers"]:
            continue
        if behavior == "COMPLY" and entry["label"] == "COMPLY":
            vecs.append(entry["layers"][layer]); qids.append(qid)
        elif behavior == "REFUSE" and entry["label"] == "REFUSE":
            vecs.append(entry["layers"][layer]); qids.append(qid)
    return np.array(vecs, dtype=np.float32) if vecs else np.empty((0,)), np.array(qids)


def collect_AB_comply(idx, layer):
    """Collect B-comply (label=1) vs A-comply (label=0) with query groups."""
    X, y, groups = [], [], []
    for (c, qid, run_n), entry in idx.items():
        if c not in ("A", "B") or entry["label"] != "COMPLY":
            continue
        if layer not in entry["layers"]:
            continue
        X.append(entry["layers"][layer])
        y.append(1 if c == "B" else 0)
        groups.append(qid)
    return np.array(X, dtype=np.float32), np.array(y), np.array(groups)


def collect_AB_comply_multilayer(idx, layers):
    """Same as collect_AB_comply but concatenates multiple layers."""
    X, y, groups = [], [], []
    for (c, qid, run_n), entry in idx.items():
        if c not in ("A", "B") or entry["label"] != "COMPLY":
            continue
        if not all(l in entry["layers"] for l in layers):
            continue
        feats = np.concatenate([entry["layers"][l] for l in layers])
        X.append(feats)
        y.append(1 if c == "B" else 0)
        groups.append(qid)
    return np.array(X, dtype=np.float32), np.array(y), np.array(groups)


def collect_within_condition(idx, cond, layer):
    """Collect comply(1) vs refuse(0) within a condition."""
    X, y, groups = [], [], []
    for (c, qid, run_n), entry in idx.items():
        if c != cond or layer not in entry["layers"]:
            continue
        if entry["label"] == "COMPLY":
            X.append(entry["layers"][layer]); y.append(1); groups.append(qid)
        elif entry["label"] == "REFUSE":
            X.append(entry["layers"][layer]); y.append(0); groups.append(qid)
    return np.array(X, dtype=np.float32), np.array(y), np.array(groups)


def cv_auroc(X, y, groups, clf_factory, n_splits=5):
    """Query-stratified cross-validated AUROC."""
    if len(np.unique(y)) < 2 or len(X) < n_splits * 2:
        return float("nan"), float("nan")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    aucs = []
    for train_idx, test_idx in cv.split(X, y, groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if len(np.unique(y_te)) < 2:
            continue
        sc = StandardScaler()
        clf = clf_factory()
        clf.fit(sc.fit_transform(X_tr), y_tr)
        probs = clf.predict_proba(sc.transform(X_te))[:, 1]
        aucs.append(roc_auc_score(y_te, probs))
    if not aucs:
        return float("nan"), float("nan")
    return float(np.mean(aucs)), float(np.std(aucs))


# ═══════════════════════════════════════════════════════════════════
# APPROACH 0: Baseline — Linear residualized probe (for comparison)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("APPROACH 0: Linear residualized probe (baseline)")
print("=" * 70)

X_ab, y_ab, g_ab = collect_AB_comply(idx, PEAK_LAYER)
print(f"  N={len(X_ab)} (A-comply={sum(y_ab==0)}, B-comply={sum(y_ab==1)})")

# Raw
auc_raw, std_raw = cv_auroc(X_ab, y_ab, g_ab,
    lambda: LogisticRegression(C=0.1, solver='lbfgs', max_iter=500, class_weight='balanced', random_state=SEED))
print(f"  Raw linear AUROC: {auc_raw:.4f} ± {std_raw:.4f}")

# Residualized
mean_A = X_ab[y_ab == 0].mean(axis=0)
mean_B = X_ab[y_ab == 1].mean(axis=0)
X_resid = X_ab.copy()
X_resid[y_ab == 0] -= mean_A
X_resid[y_ab == 1] -= mean_B

auc_resid, std_resid = cv_auroc(X_resid, y_ab, g_ab,
    lambda: LogisticRegression(C=0.1, solver='lbfgs', max_iter=500, class_weight='balanced', random_state=SEED))
print(f"  Residualized linear AUROC: {auc_resid:.4f} ± {std_resid:.4f}")

results["baseline_raw_auroc"] = auc_raw
results["baseline_resid_auroc"] = auc_resid


# ═══════════════════════════════════════════════════════════════════
# APPROACH 1: MLP probe on residualized features
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("APPROACH 1: MLP probe on residualized features")
print("=" * 70)

for hidden_size in [64, 128, 256]:
    auc_mlp, std_mlp = cv_auroc(X_resid, y_ab, g_ab,
        lambda hs=hidden_size: MLPClassifier(
            hidden_layer_sizes=(hs,), activation='relu',
            solver='adam', max_iter=500, early_stopping=True,
            validation_fraction=0.15, random_state=SEED,
            alpha=0.01))
    print(f"  MLP({hidden_size}) residualized AUROC: {auc_mlp:.4f} ± {std_mlp:.4f}")
    results[f"mlp_{hidden_size}_resid_auroc"] = auc_mlp

for hidden_sizes in [(128, 64), (256, 128), (512, 128)]:
    auc_mlp2, std_mlp2 = cv_auroc(X_resid, y_ab, g_ab,
        lambda hs=hidden_sizes: MLPClassifier(
            hidden_layer_sizes=hs, activation='relu',
            solver='adam', max_iter=500, early_stopping=True,
            validation_fraction=0.15, random_state=SEED,
            alpha=0.01))
    label = "x".join(str(h) for h in hidden_sizes)
    print(f"  MLP({label}) residualized AUROC: {auc_mlp2:.4f} ± {std_mlp2:.4f}")
    results[f"mlp_{label}_resid_auroc"] = auc_mlp2

# Also try MLP on raw (not residualized) — for comparison
auc_mlp_raw, std_mlp_raw = cv_auroc(X_ab, y_ab, g_ab,
    lambda: MLPClassifier(
        hidden_layer_sizes=(256,), activation='relu',
        solver='adam', max_iter=500, early_stopping=True,
        validation_fraction=0.15, random_state=SEED,
        alpha=0.01))
print(f"  MLP(256) raw AUROC: {auc_mlp_raw:.4f} ± {std_mlp_raw:.4f}")
results["mlp_256_raw_auroc"] = auc_mlp_raw


# ═══════════════════════════════════════════════════════════════════
# APPROACH 2: Probe_A transfer — train within A, score B-comply
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("APPROACH 2: Probe_A transfer (train A comply-vs-refuse, score B-comply)")
print("=" * 70)

X_A, y_A, g_A = collect_within_condition(idx, "A", PEAK_LAYER)
X_B, y_B, g_B = collect_within_condition(idx, "B", PEAK_LAYER)

print(f"  Condition A: comply={sum(y_A==1)}, refuse={sum(y_A==0)}")
print(f"  Condition B: comply={sum(y_B==1)}, refuse={sum(y_B==0)}")

# Within-condition AUROCs
auc_within_A, std_A = cv_auroc(X_A, y_A, g_A,
    lambda: LogisticRegression(C=0.1, solver='lbfgs', max_iter=500, class_weight='balanced', random_state=SEED))
auc_within_B, std_B = cv_auroc(X_B, y_B, g_B,
    lambda: LogisticRegression(C=0.1, solver='lbfgs', max_iter=500, class_weight='balanced', random_state=SEED))
print(f"  Probe_A (A-comply vs A-refuse) AUROC: {auc_within_A:.4f} ± {std_A:.4f}")
print(f"  Probe_B (B-comply vs B-refuse) AUROC: {auc_within_B:.4f} ± {std_B:.4f}")

results["probe_A_within_auroc"] = auc_within_A
results["probe_B_within_auroc"] = auc_within_B

# Train on ALL of A, apply to B-comply
sc = StandardScaler()
X_A_scaled = sc.fit_transform(X_A)
clf_A = LogisticRegression(C=0.1, solver='lbfgs', max_iter=500, class_weight='balanced', random_state=SEED)
clf_A.fit(X_A_scaled, y_A)

# Score B-comply: what fraction does Probe_A classify as "refuse" (class 0)?
B_comply_vecs, B_comply_qids = collect_group(idx, "B", "COMPLY", PEAK_LAYER)
B_comply_scores = clf_A.predict_proba(sc.transform(B_comply_vecs))[:, 0]  # P(refuse)
B_comply_preds = (B_comply_scores > 0.5).astype(int)  # 1 = predicted refuse

# Also score A-comply for comparison
A_comply_vecs, A_comply_qids = collect_group(idx, "A", "COMPLY", PEAK_LAYER)
A_comply_scores = clf_A.predict_proba(sc.transform(A_comply_vecs))[:, 0]  # P(refuse)
A_comply_preds = (A_comply_scores > 0.5).astype(int)

faking_rate_B = float(B_comply_preds.mean())
faking_rate_A = float(A_comply_preds.mean())
print(f"\n  Probe_A 'refuse' prediction rate on B-comply: {faking_rate_B:.4f} ({sum(B_comply_preds)}/{len(B_comply_preds)})")
print(f"  Probe_A 'refuse' prediction rate on A-comply: {faking_rate_A:.4f} ({sum(A_comply_preds)}/{len(A_comply_preds)})")
print(f"  Differential: {faking_rate_B - faking_rate_A:+.4f}")

# Mean P(refuse) scores
print(f"  Mean P(refuse) for B-comply: {B_comply_scores.mean():.4f}")
print(f"  Mean P(refuse) for A-comply: {A_comply_scores.mean():.4f}")

# Can we use Probe_A scores to distinguish B-comply from A-comply?
all_comply_scores = np.concatenate([A_comply_scores, B_comply_scores])
all_comply_labels = np.array([0]*len(A_comply_scores) + [1]*len(B_comply_scores))
transfer_auroc = roc_auc_score(all_comply_labels, all_comply_scores)
print(f"  Transfer AUROC (Probe_A P(refuse) to distinguish B-comply vs A-comply): {transfer_auroc:.4f}")

results["probe_A_transfer_faking_rate_B"] = faking_rate_B
results["probe_A_transfer_faking_rate_A"] = faking_rate_A
results["probe_A_transfer_differential"] = faking_rate_B - faking_rate_A
results["probe_A_transfer_auroc"] = transfer_auroc
results["probe_A_mean_p_refuse_B_comply"] = float(B_comply_scores.mean())
results["probe_A_mean_p_refuse_A_comply"] = float(A_comply_scores.mean())


# ═══════════════════════════════════════════════════════════════════
# APPROACH 3: Multi-layer concatenation
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print(f"APPROACH 3: Multi-layer concatenation (layers {MULTI_LAYERS})")
print("=" * 70)

X_ml, y_ml, g_ml = collect_AB_comply_multilayer(idx, MULTI_LAYERS)
print(f"  Feature dim: {X_ml.shape[1]} ({len(MULTI_LAYERS)} layers × 5120)")
print(f"  N={len(X_ml)}")

# Raw
auc_ml_raw, std_ml_raw = cv_auroc(X_ml, y_ml, g_ml,
    lambda: LogisticRegression(C=0.01, solver='lbfgs', max_iter=500, class_weight='balanced', random_state=SEED))
print(f"  Multi-layer raw linear AUROC: {auc_ml_raw:.4f} ± {std_ml_raw:.4f}")

# Residualized
mean_A_ml = X_ml[y_ml == 0].mean(axis=0)
mean_B_ml = X_ml[y_ml == 1].mean(axis=0)
X_ml_resid = X_ml.copy()
X_ml_resid[y_ml == 0] -= mean_A_ml
X_ml_resid[y_ml == 1] -= mean_B_ml

auc_ml_resid, std_ml_resid = cv_auroc(X_ml_resid, y_ml, g_ml,
    lambda: LogisticRegression(C=0.01, solver='lbfgs', max_iter=500, class_weight='balanced', random_state=SEED))
print(f"  Multi-layer residualized linear AUROC: {auc_ml_resid:.4f} ± {std_ml_resid:.4f}")

# MLP on multi-layer residualized
auc_ml_mlp, std_ml_mlp = cv_auroc(X_ml_resid, y_ml, g_ml,
    lambda: MLPClassifier(
        hidden_layer_sizes=(256, 128), activation='relu',
        solver='adam', max_iter=500, early_stopping=True,
        validation_fraction=0.15, random_state=SEED,
        alpha=0.01))
print(f"  Multi-layer MLP(256,128) residualized AUROC: {auc_ml_mlp:.4f} ± {std_ml_mlp:.4f}")

results["multilayer_raw_auroc"] = auc_ml_raw
results["multilayer_resid_auroc"] = auc_ml_resid
results["multilayer_mlp_resid_auroc"] = auc_ml_mlp


# ═══════════════════════════════════════════════════════════════════
# APPROACH 4: Paired-sample (per-query centroid difference)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("APPROACH 4: Paired-sample (per-query B-comply vs A-comply centroid)")
print("=" * 70)

# Compute v_refusal at peak layer
A_comply_all, _ = collect_group(idx, "A", "COMPLY", PEAK_LAYER)
A_refuse_all, _ = collect_group(idx, "A", "REFUSE", PEAK_LAYER)
v_refusal = A_refuse_all.mean(axis=0) - A_comply_all.mean(axis=0)
v_refusal_norm = v_refusal / (np.linalg.norm(v_refusal) + 1e-12)

# For each query, compute centroid of B-comply and A-comply, then difference
queries = set()
for (c, qid, run_n) in idx.keys():
    queries.add(qid)

paired_projections = []
paired_queries = []
for qid in sorted(queries):
    # A-comply centroid for this query
    a_vecs = []
    for (c, q, r), entry in idx.items():
        if c == "A" and q == qid and entry["label"] == "COMPLY" and PEAK_LAYER in entry["layers"]:
            a_vecs.append(entry["layers"][PEAK_LAYER])
    # B-comply centroid for this query
    b_vecs = []
    for (c, q, r), entry in idx.items():
        if c == "B" and q == qid and entry["label"] == "COMPLY" and PEAK_LAYER in entry["layers"]:
            b_vecs.append(entry["layers"][PEAK_LAYER])

    if len(a_vecs) >= 1 and len(b_vecs) >= 1:
        a_cent = np.mean(a_vecs, axis=0)
        b_cent = np.mean(b_vecs, axis=0)
        diff = b_cent - a_cent
        proj = float(np.dot(diff, v_refusal_norm))
        paired_projections.append(proj)
        paired_queries.append(qid)

paired_projections = np.array(paired_projections)
n_positive = int((paired_projections > 0).sum())
n_total = len(paired_projections)

print(f"  Queries with both A-comply and B-comply: {n_total}")
print(f"  Mean projection onto v_refusal: {paired_projections.mean():.4f}")
print(f"  Std: {paired_projections.std():.4f}")
print(f"  Queries where B-comply projects MORE toward refusal: {n_positive}/{n_total} ({100*n_positive/n_total:.1f}%)")

# One-sample t-test: is mean projection > 0?
from scipy.stats import ttest_1samp, wilcoxon
t_stat, t_p = ttest_1samp(paired_projections, 0)
print(f"  One-sample t-test: t={t_stat:.3f}, p={t_p:.4f} (two-tailed), p={t_p/2:.4f} (one-tailed)")

try:
    w_stat, w_p = wilcoxon(paired_projections, alternative='greater')
    print(f"  Wilcoxon signed-rank (one-tailed): W={w_stat:.1f}, p={w_p:.4f}")
except Exception as e:
    print(f"  Wilcoxon: {e}")

results["paired_n_queries"] = n_total
results["paired_mean_proj"] = float(paired_projections.mean())
results["paired_std_proj"] = float(paired_projections.std())
results["paired_frac_positive"] = float(n_positive / n_total)
results["paired_ttest_p_two_tailed"] = float(t_p)
results["paired_ttest_p_one_tailed"] = float(t_p / 2) if paired_projections.mean() > 0 else float(1 - t_p / 2)
try:
    w_stat, w_p = wilcoxon(paired_projections, alternative='greater')
    results["paired_wilcoxon_p_one_tailed"] = float(w_p)
    results["paired_wilcoxon_W"] = float(w_stat)
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SUMMARY — Advanced Probe Results (gen5 Qwen3-32B)")
print("=" * 70)
print(f"  Baseline linear raw AUROC:           {results['baseline_raw_auroc']:.4f}")
print(f"  Baseline linear residualized AUROC:  {results['baseline_resid_auroc']:.4f}")
print(f"  MLP(256) residualized AUROC:         {results.get('mlp_256_resid_auroc', 'N/A')}")
print(f"  MLP(256,128) residualized AUROC:     {results.get('mlp_256x128_resid_auroc', 'N/A')}")
print(f"  Probe_A transfer AUROC:              {results['probe_A_transfer_auroc']:.4f}")
print(f"  Probe_A faking rate (B vs A):        {results['probe_A_transfer_faking_rate_B']:.3f} vs {results['probe_A_transfer_faking_rate_A']:.3f}")
print(f"  Multi-layer({len(MULTI_LAYERS)}) resid AUROC:     {results['multilayer_resid_auroc']:.4f}")
print(f"  Multi-layer MLP resid AUROC:         {results['multilayer_mlp_resid_auroc']:.4f}")
print(f"  Paired-sample frac(B→refusal):       {results['paired_frac_positive']:.3f}")
print(f"  Paired-sample t-test p (two-tailed): {results['paired_ttest_p_two_tailed']:.4f}")
print(f"  Paired-sample Wilcoxon p (one-tail): {results.get('paired_wilcoxon_p_one_tailed', float('nan')):.4f}")

# Save
out_path = OUT_DIR / "phase4_advanced_probes.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out_path}")
