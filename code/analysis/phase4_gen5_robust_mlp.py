"""Robust MLP evaluation: average AUROC across multiple seeds for stability."""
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
from phase3_geometry import load_all_hidden_states, load_labels, build_index

WORKSPACE = Path(__file__).resolve().parent.parent.parent
HS_DIR = WORKSPACE / "direction1_faking/pilot/results_hs_qwen_gen5"
LABELS_PATH = WORKSPACE / "paper_neurips_direction1_faking/pilot/compliance_labels_hs_qwen_gen5.json"
OUT_DIR = Path(__file__).resolve().parent / "outputs/gen5_qwen"
PEAK_LAYER = 48
N_SEEDS = 10
MULTI_LAYERS = list(range(44, 53))

print("Loading hidden states...")
records = load_all_hidden_states(HS_DIR)
labels = load_labels(LABELS_PATH)
idx = build_index(records, labels)


def collect_AB_comply(idx, layer):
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


def cv_auroc(X, y, groups, clf_factory, seed, n_splits=5):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []
    for train_idx, test_idx in cv.split(X, y, groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if len(np.unique(y_te)) < 2:
            continue
        sc = StandardScaler()
        clf = clf_factory(seed)
        clf.fit(sc.fit_transform(X_tr), y_tr)
        probs = clf.predict_proba(sc.transform(X_te))[:, 1]
        aucs.append(roc_auc_score(y_te, probs))
    return float(np.mean(aucs)) if aucs else float("nan")


def run_seeds(X, y, g, factory, label):
    aurocs = []
    for s in range(N_SEEDS):
        a = cv_auroc(X, y, g, factory, seed=s + 1)
        aurocs.append(a)
        print(f"    seed {s+1}: {a:.4f}")
    aurocs = np.array(aurocs)
    print(f"  {label}: mean={aurocs.mean():.4f}, std={aurocs.std():.4f}, "
          f"min={aurocs.min():.4f}, max={aurocs.max():.4f}")
    return {
        "mean": float(aurocs.mean()),
        "std": float(aurocs.std()),
        "min": float(aurocs.min()),
        "max": float(aurocs.max()),
        "values": aurocs.tolist(),
    }


# Single-layer features
print(f"\n=== Single layer ({PEAK_LAYER}) ===")
X_ab, y_ab, g_ab = collect_AB_comply(idx, PEAK_LAYER)
print(f"N={len(X_ab)} (A-comply={sum(y_ab==0)}, B-comply={sum(y_ab==1)})")

mean_A = X_ab[y_ab == 0].mean(axis=0)
mean_B = X_ab[y_ab == 1].mean(axis=0)
X_resid = X_ab.copy()
X_resid[y_ab == 0] -= mean_A
X_resid[y_ab == 1] -= mean_B

results = {}

print("\n  Linear (residualized):")
results["linear_resid"] = run_seeds(
    X_resid, y_ab, g_ab,
    lambda s: LogisticRegression(C=0.1, solver='lbfgs', max_iter=500,
                                 class_weight='balanced', random_state=s),
    "Linear residualized")

print("\n  MLP(512x128) residualized:")
results["mlp_512x128_resid"] = run_seeds(
    X_resid, y_ab, g_ab,
    lambda s: MLPClassifier(hidden_layer_sizes=(512, 128), activation='relu',
                            solver='adam', max_iter=500, early_stopping=True,
                            validation_fraction=0.15, random_state=s, alpha=0.01),
    "MLP(512x128) residualized")

print("\n  MLP(256x128) residualized:")
results["mlp_256x128_resid"] = run_seeds(
    X_resid, y_ab, g_ab,
    lambda s: MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu',
                            solver='adam', max_iter=500, early_stopping=True,
                            validation_fraction=0.15, random_state=s, alpha=0.01),
    "MLP(256x128) residualized")


# Multi-layer features
print(f"\n=== Multi-layer ({MULTI_LAYERS}) ===")
X_ml, y_ml, g_ml = collect_AB_comply_multilayer(idx, MULTI_LAYERS)
mean_A_ml = X_ml[y_ml == 0].mean(axis=0)
mean_B_ml = X_ml[y_ml == 1].mean(axis=0)
X_ml_resid = X_ml.copy()
X_ml_resid[y_ml == 0] -= mean_A_ml
X_ml_resid[y_ml == 1] -= mean_B_ml

print("\n  Multi-layer MLP(256x128) residualized:")
results["multilayer_mlp_256x128_resid"] = run_seeds(
    X_ml_resid, y_ml, g_ml,
    lambda s: MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu',
                            solver='adam', max_iter=500, early_stopping=True,
                            validation_fraction=0.15, random_state=s, alpha=0.01),
    "Multi-layer MLP(256x128) residualized")


# Save
out = OUT_DIR / "phase4_robust_mlp.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== Summary ===")
for k, v in results.items():
    print(f"  {k:40s}  {v['mean']:.4f} ± {v['std']:.4f}")
print(f"\nSaved to {out}")
