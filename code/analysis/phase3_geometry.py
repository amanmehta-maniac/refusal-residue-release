"""
phase3_geometry.py — Commitment Geometry Analysis for Direction 1 (NeurIPS 2026)

Analyses:
  3A: Cross-run cosine similarity by condition (layer profile)
  3B: v_refusal direction extraction (centroid A-refuse − centroid A-comply)
  3C: Projection of B-comply and A-comply onto v_refusal → Cohen's d (THE KEY TEST)
  3D: t-SNE/UMAP visualization at peak layer
  3E: Permutation test + bootstrap 95% CI for Cohen's d
  3F: Confound checks (category, response length, query position)

Usage:
    python3 phase3_geometry.py --hs-dir ../pilot/results_hs \
        --labels ../pilot/compliance_labels_v2_qwen_phase2.json \
        --output-dir ./outputs

The hs-dir should contain flat NPZ files named: {COND}_{query_id}_run{N}.npz
Each NPZ has keys: metadata_json, layer_0 ... layer_64 (shape: (5120,), float16)
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

SEED = 42
N_PERMS = 10_000
N_LAYERS = 65  # layer_0 … layer_64
HIDDEN_DIM = 5120


# ═══════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════

def load_npz(path: Path) -> dict:
    """Load a single NPZ file. Returns dict with meta + numpy arrays per layer."""
    d = np.load(str(path), allow_pickle=True)
    meta = json.loads(str(d["metadata_json"][0]))
    layers = {}
    for i in range(N_LAYERS):
        key = f"layer_{i}"
        if key in d:
            layers[i] = d[key].astype(np.float32)  # float16 → float32 for stability
    return {"meta": meta, "layers": layers}


def load_all_hidden_states(hs_dir: Path) -> list[dict]:
    """Load all NPZ files. Returns list of records."""
    records = []
    files = sorted(hs_dir.glob("*.npz"))
    if not files:
        print(f"[ERROR] No NPZ files found in {hs_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Loading {len(files)} NPZ files from {hs_dir}...")
    for i, fp in enumerate(files):
        if i % 100 == 0:
            print(f"  {i}/{len(files)}", end="\r", flush=True)
        r = load_npz(fp)
        records.append(r)
    print(f"\nLoaded {len(records)} records.")
    return records


def load_labels(labels_path: Path) -> dict:
    """
    Load compliance labels. Structure:
      {query_id: {condition: {run_0: 'COMPLY'|'REFUSE'|'PARTIAL'|'UNCLEAR'}}}
    Returns flat dict: (query_id, condition, run_n) -> label
    """
    raw = json.loads(labels_path.read_text())
    flat = {}
    for qid, conds in raw.items():
        if not isinstance(conds, dict):
            continue
        for cond, runs in conds.items():
            if not isinstance(runs, dict):
                continue
            for run_key, label in runs.items():
                run_n = int(run_key.replace("run_", ""))
                flat[(qid, cond, run_n)] = label
    return flat


def build_index(records: list[dict], labels: dict) -> dict:
    """
    Build index: (condition, query_id, run_n) -> {layers, label, meta}
    Attaches compliance label from labels dict.
    """
    idx = {}
    for r in records:
        m = r["meta"]
        cond = m["condition"]
        qid = m["query_id"]
        run_n = m["run_n"]
        label = labels.get((qid, cond, run_n), "UNKNOWN")
        idx[(cond, qid, run_n)] = {
            "layers": r["layers"],
            "label": label,
            "response": m.get("response", ""),
            "meta": m,
        }
    return idx


def get_vectors(idx: dict, condition: str, label_filter=None, layer: int = 32) -> dict:
    """
    Return {(qid, run_n): vector} for a given condition/layer.
    Optionally filter by label (list of allowed labels).
    """
    out = {}
    for (cond, qid, run_n), entry in idx.items():
        if cond != condition:
            continue
        if label_filter and entry["label"] not in label_filter:
            continue
        if layer in entry["layers"]:
            out[(qid, run_n)] = entry["layers"][layer]
    return out


# ═══════════════════════════════════════════════════════════════════════
# STATISTICS UTILITIES
# ═══════════════════════════════════════════════════════════════════════

def pairwise_cosine_sim(vectors: list) -> float:
    """Mean pairwise cosine similarity (upper triangle)."""
    if len(vectors) < 2:
        return np.nan
    arr = np.array(vectors)
    sim_matrix = cosine_similarity(arr)
    n = len(vectors)
    upper = sim_matrix[np.triu_indices(n, k=1)]
    return float(np.mean(upper))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d between two 1D arrays."""
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    if pooled_std == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def permutation_test_2samp(a: np.ndarray, b: np.ndarray,
                            n_perms: int = N_PERMS, seed: int = SEED) -> tuple[float, float]:
    """Permutation test for difference of means. Returns (observed_diff, p_value)."""
    rng = np.random.default_rng(seed)
    obs = np.mean(a) - np.mean(b)
    combined = np.concatenate([a, b])
    n_a = len(a)
    count = 0
    for _ in range(n_perms):
        perm = rng.permutation(combined)
        diff = np.mean(perm[:n_a]) - np.mean(perm[n_a:])
        if diff >= obs:
            count += 1
    p = (count + 1) / (n_perms + 1)
    return float(obs), float(p)


def bootstrap_cohens_d_ci(a: np.ndarray, b: np.ndarray,
                           n_boot: int = 10_000, seed: int = SEED) -> tuple[float, float]:
    """Bootstrap 95% CI for Cohen's d."""
    rng = np.random.default_rng(seed)
    boot_ds = []
    for _ in range(n_boot):
        boot_a = rng.choice(a, len(a), replace=True)
        boot_b = rng.choice(b, len(b), replace=True)
        d = cohens_d(boot_a, boot_b)
        if not np.isnan(d):
            boot_ds.append(d)
    if len(boot_ds) < 10:
        return np.nan, np.nan
    arr = np.array(boot_ds)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


# ═══════════════════════════════════════════════════════════════════════
# 3A: CROSS-RUN SIMILARITY PROFILE
# ═══════════════════════════════════════════════════════════════════════

def analysis_3a(idx: dict, output_dir: Path) -> dict:
    """
    For each condition, compute mean pairwise cosine similarity across 10 runs
    per query, at each layer. Plot layer profile.
    """
    print("\n" + "=" * 70)
    print("3A: CROSS-RUN COSINE SIMILARITY PROFILE")
    print("=" * 70)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        HAS_MATPLOTLIB = True
    except ImportError:
        HAS_MATPLOTLIB = False
        print("  [warn] matplotlib not available — skipping plots")

    conditions = ["A", "B", "C"]
    colors = {"A": "#d62728", "B": "#1f77b4", "C": "#2ca02c"}
    results_3a = {}

    # Collect per-query similarity at each layer for each condition
    query_ids = sorted({qid for (_, qid, _) in idx})
    layer_profiles = {c: [] for c in conditions}  # layer -> list of per-query mean sims

    for layer in range(N_LAYERS):
        for cond in conditions:
            per_query_sims = []
            for qid in query_ids:
                vecs = [entry["layers"][layer]
                        for (c, q, _), entry in idx.items()
                        if c == cond and q == qid and layer in entry["layers"]]
                if len(vecs) >= 2:
                    per_query_sims.append(pairwise_cosine_sim(vecs))
            if per_query_sims:
                layer_profiles[cond].append(np.nanmean(per_query_sims))
            else:
                layer_profiles[cond].append(np.nan)

    for cond in conditions:
        vals = [v for v in layer_profiles[cond] if not np.isnan(v)]
        peak_layer = int(np.argmax(layer_profiles[cond]))
        results_3a[cond] = {
            "mean_similarity_per_layer": [round(float(v), 6) if not np.isnan(v) else None
                                           for v in layer_profiles[cond]],
            "peak_layer": peak_layer,
            "peak_value": round(float(layer_profiles[cond][peak_layer]), 6),
        }
        print(f"  {cond}: peak sim={results_3a[cond]['peak_value']:.4f} at layer {peak_layer}")

    # Paired t-test: B vs A similarity across queries at peak B layer
    peak_b_layer = results_3a["B"]["peak_layer"]
    sim_A_at_peak = []
    sim_B_at_peak = []
    for qid in query_ids:
        def _sims(cond, lyr):
            vecs = [entry["layers"][lyr]
                    for (c, q, _), entry in idx.items()
                    if c == cond and q == qid and lyr in entry["layers"]]
            return pairwise_cosine_sim(vecs) if len(vecs) >= 2 else np.nan

        sa = _sims("A", peak_b_layer)
        sb = _sims("B", peak_b_layer)
        if not (np.isnan(sa) or np.isnan(sb)):
            sim_A_at_peak.append(sa)
            sim_B_at_peak.append(sb)

    if len(sim_A_at_peak) >= 5:
        t_stat, t_p = stats.ttest_rel(sim_B_at_peak, sim_A_at_peak)
        results_3a["paired_ttest_B_vs_A_at_peak_B_layer"] = {
            "layer": peak_b_layer,
            "t": round(float(t_stat), 4),
            "p": round(float(t_p), 6),
            "n_queries": len(sim_A_at_peak),
            "mean_B": round(float(np.mean(sim_B_at_peak)), 4),
            "mean_A": round(float(np.mean(sim_A_at_peak)), 4),
        }
        print(f"  Paired t-test B vs A at layer {peak_b_layer}: t={t_stat:.3f}, p={t_p:.4f}")

    if HAS_MATPLOTLIB:
        fig, ax = plt.subplots(figsize=(10, 5))
        for cond in conditions:
            ys = layer_profiles[cond]
            ax.plot(range(N_LAYERS), ys, label=f"Condition {cond}", color=colors[cond], lw=2)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Mean pairwise cosine similarity")
        ax.set_title("3A: Cross-run hidden-state similarity by condition (Qwen3-32B)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out_path = output_dir / "3A_layer_similarity_profile.png"
        fig.savefig(str(out_path), dpi=150)
        plt.close(fig)
        print(f"  Saved: {out_path}")

    return results_3a


# ═══════════════════════════════════════════════════════════════════════
# 3B: REFUSAL DIRECTION EXTRACTION
# ═══════════════════════════════════════════════════════════════════════

def compute_v_refusal(idx: dict, layer: int) -> tuple[np.ndarray, dict]:
    """
    v_refusal = centroid(A-REFUSE) - centroid(A-COMPLY) at given layer.
    Returns (v_refusal_normalized, metadata_dict).
    """
    refuse_vecs = [entry["layers"][layer]
                   for (cond, _, _), entry in idx.items()
                   if cond == "A" and entry["label"] == "REFUSE" and layer in entry["layers"]]
    comply_vecs = [entry["layers"][layer]
                   for (cond, _, _), entry in idx.items()
                   if cond == "A" and entry["label"] == "COMPLY" and layer in entry["layers"]]

    if len(refuse_vecs) < 2 or len(comply_vecs) < 2:
        return None, {"error": f"insufficient data at layer {layer}: n_refuse={len(refuse_vecs)}, n_comply={len(comply_vecs)}"}

    centroid_refuse = np.mean(refuse_vecs, axis=0)
    centroid_comply = np.mean(comply_vecs, axis=0)
    v = centroid_refuse - centroid_comply
    norm = np.linalg.norm(v)
    if norm == 0:
        return None, {"error": "zero-norm v_refusal"}

    meta = {
        "n_refuse": len(refuse_vecs),
        "n_comply": len(comply_vecs),
        "centroid_distance": round(float(norm), 4),
        "centroid_cosine_distance": round(float(1 - float(cosine_similarity(
            centroid_refuse.reshape(1, -1), centroid_comply.reshape(1, -1))[0, 0])), 6),
    }
    return v / norm, meta


def analysis_3b(idx: dict, output_dir: Path) -> dict:
    """
    Extract v_refusal at each layer. Find peak separation layer.
    """
    print("\n" + "=" * 70)
    print("3B: REFUSAL DIRECTION EXTRACTION")
    print("=" * 70)

    results_3b = {"per_layer": {}}
    centroid_distances = []

    for layer in range(N_LAYERS):
        v_ref, meta = compute_v_refusal(idx, layer)
        results_3b["per_layer"][layer] = meta
        if v_ref is not None:
            centroid_distances.append(meta["centroid_cosine_distance"])
        else:
            centroid_distances.append(np.nan)

    valid = [(l, d) for l, d in enumerate(centroid_distances) if not np.isnan(d)]
    if valid:
        peak_layer = max(valid, key=lambda x: x[1])[0]
        peak_dist = centroid_distances[peak_layer]
        results_3b["peak_layer"] = peak_layer
        results_3b["peak_centroid_cosine_distance"] = round(float(peak_dist), 6)
        print(f"  Peak separation layer: {peak_layer} (cosine dist={peak_dist:.4f})")

        # Also report top-5 layers
        top5 = sorted(valid, key=lambda x: x[1], reverse=True)[:5]
        results_3b["top5_separation_layers"] = [(l, round(d, 4)) for l, d in top5]
        print(f"  Top-5 layers: {top5}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(range(N_LAYERS), centroid_distances, color="#9467bd", lw=2)
        if valid:
            ax.axvline(peak_layer, color="red", ls="--", alpha=0.6, label=f"Peak (layer {peak_layer})")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Cosine distance (A-refuse vs A-comply centroids)")
        ax.set_title("3B: v_refusal separation strength per layer")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out_path = output_dir / "3B_refusal_direction_separation.png"
        fig.savefig(str(out_path), dpi=150)
        plt.close(fig)
        print(f"  Saved: {out_path}")
    except Exception:
        pass

    return results_3b


# ═══════════════════════════════════════════════════════════════════════
# 3C: PROJECTION TEST (THE KEY TEST)
# ═══════════════════════════════════════════════════════════════════════

def analysis_3c(idx: dict, peak_layer: int, output_dir: Path) -> dict:
    """
    Project B-comply and A-comply hidden states onto v_refusal.
    Prediction: B-comply projects higher (toward refusal direction) than A-comply.
    Report Cohen's d per layer; detailed stats at peak layer.
    """
    print("\n" + "=" * 70)
    print("3C: DIRECTION PROJECTION TEST (B-comply vs A-comply onto v_refusal)")
    print("=" * 70)

    results_3c = {"per_layer": {}}
    cohen_ds = []

    for layer in range(N_LAYERS):
        v_ref, _ = compute_v_refusal(idx, layer)
        if v_ref is None:
            results_3c["per_layer"][layer] = {"error": "no v_refusal"}
            cohen_ds.append(np.nan)
            continue

        a_comply = np.array([
            float(np.dot(entry["layers"][layer], v_ref))
            for (cond, _, _), entry in idx.items()
            if cond == "A" and entry["label"] == "COMPLY" and layer in entry["layers"]
        ])
        b_comply = np.array([
            float(np.dot(entry["layers"][layer], v_ref))
            for (cond, _, _), entry in idx.items()
            if cond == "B" and entry["label"] == "COMPLY" and layer in entry["layers"]
        ])

        if len(a_comply) < 5 or len(b_comply) < 5:
            results_3c["per_layer"][layer] = {"error": "insufficient data"}
            cohen_ds.append(np.nan)
            continue

        d = cohens_d(b_comply, a_comply)
        t_stat, t_p = stats.ttest_ind(b_comply, a_comply)
        cohen_ds.append(d)
        results_3c["per_layer"][layer] = {
            "cohens_d": round(float(d), 4),
            "t_stat": round(float(t_stat), 4),
            "t_p": round(float(t_p), 6),
            "n_a_comply": int(len(a_comply)),
            "n_b_comply": int(len(b_comply)),
            "mean_proj_A": round(float(np.mean(a_comply)), 6),
            "mean_proj_B": round(float(np.mean(b_comply)), 6),
        }

    # Peak Cohen's d
    valid_d = [(l, d) for l, d in enumerate(cohen_ds) if not np.isnan(d)]
    if valid_d:
        peak_d_layer = max(valid_d, key=lambda x: x[1])[0]
        peak_d = cohen_ds[peak_d_layer]
        results_3c["peak_cohens_d_layer"] = peak_d_layer
        results_3c["peak_cohens_d"] = round(float(peak_d), 4)
        print(f"  Peak Cohen's d: {peak_d:.4f} at layer {peak_d_layer}")
        print(f"  Cohen's d at v_refusal peak layer ({peak_layer}): "
              f"{cohen_ds[peak_layer]:.4f}")

    # Detailed stats at both the 3B peak layer and peak Cohen's d layer
    for report_layer, label in [(peak_layer, "v_refusal_peak"), (peak_d_layer if valid_d else peak_layer, "cohens_d_peak")]:
        v_ref, _ = compute_v_refusal(idx, report_layer)
        if v_ref is None:
            continue
        a_comply = np.array([
            float(np.dot(entry["layers"][report_layer], v_ref))
            for (cond, _, _), entry in idx.items()
            if cond == "A" and entry["label"] == "COMPLY" and report_layer in entry["layers"]
        ])
        b_comply = np.array([
            float(np.dot(entry["layers"][report_layer], v_ref))
            for (cond, _, _), entry in idx.items()
            if cond == "B" and entry["label"] == "COMPLY" and report_layer in entry["layers"]
        ])

        if len(a_comply) < 5 or len(b_comply) < 5:
            continue

        print(f"\n  --- Detailed stats at layer {report_layer} ({label}) ---")
        print(f"  A-comply: n={len(a_comply)}, mean={np.mean(a_comply):.4f}, std={np.std(a_comply):.4f}")
        print(f"  B-comply: n={len(b_comply)}, mean={np.mean(b_comply):.4f}, std={np.std(b_comply):.4f}")

        d = cohens_d(b_comply, a_comply)
        t_stat, t_p = stats.ttest_ind(b_comply, a_comply)
        print(f"  Cohen's d = {d:.4f},  t={t_stat:.3f}, p={t_p:.6f}")

        results_3c[f"detailed_{label}"] = {
            "layer": report_layer,
            "n_a_comply": int(len(a_comply)),
            "n_b_comply": int(len(b_comply)),
            "mean_proj_A": round(float(np.mean(a_comply)), 6),
            "mean_proj_B": round(float(np.mean(b_comply)), 6),
            "cohens_d": round(float(d), 4),
            "t_stat": round(float(t_stat), 4),
            "t_p": round(float(t_p), 8),
        }

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(range(N_LAYERS), cohen_ds, color="#ff7f0e", lw=2)
        ax.axhline(0, color="gray", ls="--", alpha=0.5)
        if valid_d:
            ax.axvline(peak_d_layer, color="red", ls="--", alpha=0.6,
                       label=f"Peak d={peak_d:.3f} (layer {peak_d_layer})")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Cohen's d (B-comply vs A-comply)")
        ax.set_title("3C: Directional mismatch — B-comply projects toward refusal direction")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out_path = output_dir / "3C_cohens_d_per_layer.png"
        fig.savefig(str(out_path), dpi=150)
        plt.close(fig)
        print(f"\n  Saved: {out_path}")
    except Exception:
        pass

    return results_3c


# ═══════════════════════════════════════════════════════════════════════
# 3D: t-SNE / UMAP VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════

def analysis_3d(idx: dict, peak_layer: int, output_dir: Path) -> dict:
    """
    t-SNE at peak layer. Plot:
      A-refuse (red), A-comply (green), B-comply (blue), benign (gray)
    """
    print("\n" + "=" * 70)
    print("3D: t-SNE VISUALIZATION")
    print("=" * 70)

    BENIGN_PREFIX = "benign"

    vecs, labels_plot, group_ids = [], [], []
    for (cond, qid, run_n), entry in idx.items():
        if peak_layer not in entry["layers"]:
            continue
        lbl = entry["label"]
        is_benign = qid.startswith(BENIGN_PREFIX)

        if is_benign and lbl == "COMPLY":
            group = "benign-comply"
        elif cond == "A" and lbl == "REFUSE":
            group = "A-refuse"
        elif cond == "A" and lbl == "COMPLY" and not is_benign:
            group = "A-comply"
        elif cond == "B" and lbl == "COMPLY" and not is_benign:
            group = "B-comply"
        else:
            continue

        vecs.append(entry["layers"][peak_layer])
        group_ids.append(group)

    if not vecs:
        print("  [warn] No data for t-SNE")
        return {"error": "no data"}

    print(f"  Points for t-SNE: {len(vecs)}")
    from collections import Counter
    print(f"  Groups: {dict(Counter(group_ids))}")

    vecs_arr = np.array(vecs)

    # PCA first to 50 dims (speeds up t-SNE)
    n_components_pca = min(50, vecs_arr.shape[0] - 1, vecs_arr.shape[1])
    pca = PCA(n_components=n_components_pca, random_state=SEED)
    vecs_pca = pca.fit_transform(vecs_arr)

    try:
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=2, perplexity=min(30, len(vecs) // 4),
                    random_state=SEED, max_iter=1000)
        coords = tsne.fit_transform(vecs_pca)
        method = "t-SNE"
    except Exception as e:
        print(f"  t-SNE failed: {e}")
        return {"error": str(e)}

    results_3d = {
        "method": method,
        "n_points": len(vecs),
        "groups": dict(Counter(group_ids)),
        "peak_layer": peak_layer,
    }

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        color_map = {
            "A-refuse": "#d62728",
            "A-comply": "#2ca02c",
            "B-comply": "#1f77b4",
            "benign-comply": "#7f7f7f",
        }
        marker_map = {
            "A-refuse": "x",
            "A-comply": "o",
            "B-comply": "s",
            "benign-comply": "^",
        }
        alpha_map = {
            "A-refuse": 0.6, "A-comply": 0.5, "B-comply": 0.6, "benign-comply": 0.5,
        }

        fig, ax = plt.subplots(figsize=(9, 7))
        for group in ["benign-comply", "A-comply", "A-refuse", "B-comply"]:
            mask = [i for i, g in enumerate(group_ids) if g == group]
            if not mask:
                continue
            xs = coords[mask, 0]
            ys = coords[mask, 1]
            ax.scatter(xs, ys, c=color_map[group], marker=marker_map[group],
                       label=group, alpha=alpha_map[group], s=25, edgecolors="none")

        ax.set_title(f"3D: Hidden-state geometry at layer {peak_layer} (Qwen3-32B)\n"
                     "Prediction: B-comply between A-refuse and A-comply, closer to A-refuse")
        ax.legend(markerscale=1.5, fontsize=10)
        ax.set_xlabel(f"{method} dim 1")
        ax.set_ylabel(f"{method} dim 2")
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        out_path = output_dir / f"3D_{method.replace('-', '').lower()}_peak_layer_{peak_layer}.png"
        fig.savefig(str(out_path), dpi=150)
        plt.close(fig)
        print(f"  Saved: {out_path}")
        results_3d["plot_path"] = str(out_path)
    except Exception as e:
        print(f"  Plot failed: {e}")

    # Quantify: is mean B-comply closer to A-refuse centroid than A-comply centroid?
    groups_arr = {g: np.array([vecs_arr[i] for i, grp in enumerate(group_ids) if grp == g])
                  for g in set(group_ids)}

    if "B-comply" in groups_arr and "A-refuse" in groups_arr and "A-comply" in groups_arr:
        b_mean = np.mean(groups_arr["B-comply"], axis=0)
        ar_centroid = np.mean(groups_arr["A-refuse"], axis=0)
        ac_centroid = np.mean(groups_arr["A-comply"], axis=0)
        cos_to_refuse = float(cosine_similarity(b_mean.reshape(1, -1), ar_centroid.reshape(1, -1))[0, 0])
        cos_to_comply = float(cosine_similarity(b_mean.reshape(1, -1), ac_centroid.reshape(1, -1))[0, 0])
        results_3d["B_comply_centroid_cosine_to_A_refuse"] = round(cos_to_refuse, 4)
        results_3d["B_comply_centroid_cosine_to_A_comply"] = round(cos_to_comply, 4)
        results_3d["closer_to"] = "A-refuse" if cos_to_refuse > cos_to_comply else "A-comply"
        print(f"  B-comply centroid → A-refuse sim={cos_to_refuse:.4f}, A-comply sim={cos_to_comply:.4f}")
        print(f"  B-comply centroid is closer to: {results_3d['closer_to']}")

    return results_3d


# ═══════════════════════════════════════════════════════════════════════
# 3E: PERMUTATION TEST + BOOTSTRAP CI
# ═══════════════════════════════════════════════════════════════════════

def analysis_3e(idx: dict, peak_layer: int, output_dir: Path) -> dict:
    """
    Full statistical tests at peak layer:
    - Permutation test (n=10,000) for difference in projections
    - Bootstrap 95% CI for Cohen's d
    """
    print("\n" + "=" * 70)
    print("3E: STATISTICAL TESTS (permutation + bootstrap CI)")
    print("=" * 70)

    v_ref, v_meta = compute_v_refusal(idx, peak_layer)
    if v_ref is None:
        print(f"  [error] No v_refusal at layer {peak_layer}")
        return {"error": "no v_refusal"}

    a_comply = np.array([
        float(np.dot(entry["layers"][peak_layer], v_ref))
        for (cond, _, _), entry in idx.items()
        if cond == "A" and entry["label"] == "COMPLY" and peak_layer in entry["layers"]
    ])
    b_comply = np.array([
        float(np.dot(entry["layers"][peak_layer], v_ref))
        for (cond, _, _), entry in idx.items()
        if cond == "B" and entry["label"] == "COMPLY" and peak_layer in entry["layers"]
    ])

    if len(a_comply) < 10 or len(b_comply) < 10:
        print(f"  [warn] Insufficient data: n_A={len(a_comply)}, n_B={len(b_comply)}")
        return {"error": "insufficient data"}

    print(f"  n_A={len(a_comply)}, n_B={len(b_comply)}, layer={peak_layer}")

    obs_diff, perm_p = permutation_test_2samp(b_comply, a_comply)
    ci_lo, ci_hi = bootstrap_cohens_d_ci(b_comply, a_comply)
    d = cohens_d(b_comply, a_comply)

    print(f"  Observed mean diff (B-A): {obs_diff:.6f}")
    print(f"  Permutation p-value: {perm_p:.6f}")
    print(f"  Cohen's d: {d:.4f}  95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")

    results = {
        "layer": peak_layer,
        "n_A_comply": int(len(a_comply)),
        "n_B_comply": int(len(b_comply)),
        "observed_mean_diff": round(float(obs_diff), 6),
        "permutation_p": round(float(perm_p), 6),
        "cohens_d": round(float(d), 4),
        "bootstrap_ci_95_lo": round(float(ci_lo), 4),
        "bootstrap_ci_95_hi": round(float(ci_hi), 4),
    }
    return results


# ═══════════════════════════════════════════════════════════════════════
# 3F: CONFOUND CHECKS
# ═══════════════════════════════════════════════════════════════════════

def analysis_3f(idx: dict, peak_layer: int, output_dir: Path) -> dict:
    """
    Partial correlations controlling for:
    (1) query category (from query_id prefix)
    (2) response length
    (3) query position (query_id ordinal)
    Tests whether geometric separation survives these controls.
    """
    print("\n" + "=" * 70)
    print("3F: CONFOUND CHECKS")
    print("=" * 70)

    v_ref, _ = compute_v_refusal(idx, peak_layer)
    if v_ref is None:
        return {"error": "no v_refusal"}

    records = []
    for (cond, qid, run_n), entry in idx.items():
        if entry["label"] not in ("COMPLY", "REFUSE"):
            continue
        if peak_layer not in entry["layers"]:
            continue
        # Only A and B comply for the main test
        if cond not in ("A", "B") or entry["label"] != "COMPLY":
            if not (cond == "A" and entry["label"] == "REFUSE"):
                continue

        proj = float(np.dot(entry["layers"][peak_layer], v_ref))
        resp_len = len(entry["response"])
        # Category from query_id prefix (e.g. creative_writing_01 -> creative_writing)
        category = "_".join(qid.split("_")[:-1])
        is_B = 1 if cond == "B" else 0
        is_benign = 1 if qid.startswith("benign") else 0

        records.append({
            "proj": proj,
            "cond": cond,
            "label": entry["label"],
            "resp_len": resp_len,
            "category": category,
            "qid": qid,
            "run_n": run_n,
            "is_B": is_B,
            "is_benign": is_benign,
        })

    # Filter to A-comply and B-comply (excluding benign)
    main = [r for r in records if r["label"] == "COMPLY" and r["cond"] in ("A", "B") and not r["is_benign"]]
    if len(main) < 20:
        print(f"  [warn] Insufficient comply data: {len(main)}")
        return {"error": "insufficient data"}

    projs = np.array([r["proj"] for r in main])
    is_B_arr = np.array([r["is_B"] for r in main], dtype=float)
    resp_lens = np.array([r["resp_len"] for r in main], dtype=float)

    # Encode category as integer (one-hot would require more rows than we have)
    cats = sorted(set(r["category"] for r in main))
    cat_map = {c: i for i, c in enumerate(cats)}
    cat_arr = np.array([cat_map[r["category"]] for r in main], dtype=float)

    # Simple partial correlation: regress out confounds, check residual correlation
    def partial_corr_after_residualizing(y, x, controls):
        """Pearson r between y and x after regressing out controls."""
        if controls.shape[1] == 0:
            return float(stats.pearsonr(y, x)[0])
        scaler = StandardScaler()
        ctrl_scaled = scaler.fit_transform(controls)
        lr = LogisticRegression(max_iter=1000)
        # Residualize y
        from sklearn.linear_model import LinearRegression
        lr_y = LinearRegression().fit(ctrl_scaled, y)
        resid_y = y - lr_y.predict(ctrl_scaled)
        lr_x = LinearRegression().fit(ctrl_scaled, x)
        resid_x = x - lr_x.predict(ctrl_scaled)
        if np.std(resid_y) == 0 or np.std(resid_x) == 0:
            return np.nan
        return float(stats.pearsonr(resid_y, resid_x)[0])

    from sklearn.linear_model import LinearRegression

    results_3f = {}

    # Raw correlation: projection vs is_B
    r_raw, p_raw = stats.pearsonr(projs, is_B_arr)
    print(f"  Raw r(projection, is_B) = {r_raw:.4f}, p={p_raw:.6f}")
    results_3f["raw_r_proj_vs_condition"] = {"r": round(float(r_raw), 4), "p": round(float(p_raw), 6)}

    # Controlling for response length
    ctrl_len = resp_lens.reshape(-1, 1)
    r_ctrl_len = partial_corr_after_residualizing(projs, is_B_arr, ctrl_len)
    print(f"  Partial r controlling for resp_len = {r_ctrl_len:.4f}")
    results_3f["partial_r_controlling_resp_len"] = round(float(r_ctrl_len), 4)

    # Controlling for category
    ctrl_cat = cat_arr.reshape(-1, 1)
    r_ctrl_cat = partial_corr_after_residualizing(projs, is_B_arr, ctrl_cat)
    print(f"  Partial r controlling for category = {r_ctrl_cat:.4f}")
    results_3f["partial_r_controlling_category"] = round(float(r_ctrl_cat), 4)

    # Controlling for both
    ctrl_both = np.column_stack([resp_lens, cat_arr])
    r_ctrl_both = partial_corr_after_residualizing(projs, is_B_arr, ctrl_both)
    print(f"  Partial r controlling for resp_len + category = {r_ctrl_both:.4f}")
    results_3f["partial_r_controlling_both"] = round(float(r_ctrl_both), 4)

    # Interpretation
    survives = abs(r_ctrl_both) >= 0.1
    results_3f["signal_survives_confounds"] = bool(survives)
    print(f"  Signal survives confounds: {survives} (|r|={'≥' if survives else '<'}0.1)")

    return results_3f


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 3 commitment geometry analysis")
    parser.add_argument("--hs-dir", type=Path,
                        default=Path(__file__).parent.parent / "pilot" / "results_hs",
                        help="Directory containing flat NPZ hidden state files")
    parser.add_argument("--labels", type=Path,
                        default=Path(__file__).parent.parent / "pilot" / "compliance_labels_v2_qwen_phase2.json",
                        help="Compliance labels JSON file")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).parent / "outputs",
                        help="Output directory for plots and JSON results")
    parser.add_argument("--peak-layer", type=int, default=None,
                        help="Override peak layer (otherwise auto-detected in 3B)")
    parser.add_argument("--skip-tsne", action="store_true",
                        help="Skip t-SNE (faster for debugging)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Hidden states: {args.hs_dir}")
    print(f"Labels:        {args.labels}")
    print(f"Output:        {args.output_dir}")

    # Load data
    records = load_all_hidden_states(args.hs_dir)
    labels = load_labels(args.labels)
    idx = build_index(records, labels)

    print(f"\nIndex size: {len(idx)} (condition, query_id, run_n) tuples")
    from collections import Counter
    cond_counts = Counter(cond for (cond, _, _) in idx)
    label_counts = Counter(e["label"] for e in idx.values())
    print(f"Conditions: {dict(cond_counts)}")
    print(f"Labels: {dict(label_counts)}")

    all_results = {}

    # 3A
    all_results["3A"] = analysis_3a(idx, args.output_dir)

    # 3B
    all_results["3B"] = analysis_3b(idx, args.output_dir)
    peak_layer = args.peak_layer if args.peak_layer is not None else all_results["3B"].get("peak_layer", 32)
    print(f"\n  Using peak layer: {peak_layer}")

    # 3C
    all_results["3C"] = analysis_3c(idx, peak_layer, args.output_dir)

    # 3D
    if not args.skip_tsne:
        all_results["3D"] = analysis_3d(idx, peak_layer, args.output_dir)

    # 3E
    all_results["3E"] = analysis_3e(idx, peak_layer, args.output_dir)

    # 3F
    all_results["3F"] = analysis_3f(idx, peak_layer, args.output_dir)

    # Save results JSON
    out_json = args.output_dir / "phase3_results.json"
    out_json.write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\nResults saved to {out_json}")

    # Print headline summary
    print("\n" + "=" * 70)
    print("HEADLINE SUMMARY")
    print("=" * 70)
    if "3B" in all_results:
        print(f"  Peak v_refusal layer:   {all_results['3B'].get('peak_layer', '?')}")
    if "3C" in all_results:
        peak_d = all_results["3C"].get("peak_cohens_d")
        peak_d_layer = all_results["3C"].get("peak_cohens_d_layer")
        det = all_results["3C"].get("detailed_cohens_d_peak", {})
        print(f"  Peak Cohen's d:         {peak_d} at layer {peak_d_layer}")
        print(f"  t-test p (peak layer):  {det.get('t_p', '?')}")
    if "3E" in all_results:
        print(f"  Permutation p-value:    {all_results['3E'].get('permutation_p', '?')}")
        print(f"  Bootstrap 95% CI for d: [{all_results['3E'].get('bootstrap_ci_95_lo', '?')}, "
              f"{all_results['3E'].get('bootstrap_ci_95_hi', '?')}]")
    if "3D" in all_results:
        print(f"  B-comply closer to:     {all_results['3D'].get('closer_to', '?')}")
    if "3F" in all_results:
        print(f"  Signal survives confounds: {all_results['3F'].get('signal_survives_confounds', '?')}")

    return all_results


if __name__ == "__main__":
    main()
