"""
B1 — Nonlinear-confound diagnostic.

Question: when our MLP probe achieves AUROC=0.76 distinguishing B-comply from
A-comply on residualized features, is it really detecting monitoring-influenced
compliance, or is it recovering condition identity (system-prompt encoding)
via nonlinear feature interactions even after mean-subtraction?

Direct test: run the SAME MLP architecture on B-refuse vs A-refuse residualized
features. Refusal samples are by hypothesis NOT alignment-faking events: the
model genuinely refuses regardless of monitoring. So if the MLP can still
discriminate B-refuse from A-refuse, the signal is condition identity, not
faking.

Decision rule:
  - AUROC ~ 0.5 (within shuffle baseline ± std):  the comply-vs-comply MLP
    signal is genuinely faking-specific. STRONG result.
  - AUROC > 0.6:  the MLP recovers condition identity nonlinearly. WEAKENS the
    paper's central detection claim.
  - 0.5 < AUROC < 0.6:  ambiguous; probably partial nonlinear-confound recovery.

Run on both Qwen3-32B (peak layer 48) and Llama-3.1-8B (peak layer 32),
matching the existing Table 2 protocol exactly: residualized features, 10
seeds, query-stratified 5-fold CV, MLP(512x128) and MLP(256x128).
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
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
N_SEEDS = 10


def collect_AB_for_label(idx, layer, target_label):
    """Pull (B vs A) features for samples with `target_label`. Returns X, y, groups (qid)."""
    X, y, groups = [], [], []
    for (c, qid, run_n), entry in idx.items():
        if c not in ("A", "B") or entry["label"] != target_label:
            continue
        if layer not in entry["layers"]:
            continue
        X.append(entry["layers"][layer])
        y.append(1 if c == "B" else 0)
        groups.append(qid)
    return np.array(X, dtype=np.float32), np.array(y), np.array(groups)


def cv_auroc(X, y, groups, clf_factory, seed, n_splits=5):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in cv.split(X, y, groups):
        if len(np.unique(y[te])) < 2:
            continue
        sc = StandardScaler()
        clf = clf_factory(seed)
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        probs = clf.predict_proba(sc.transform(X[te]))[:, 1]
        aucs.append(roc_auc_score(y[te], probs))
    return float(np.mean(aucs)) if aucs else float("nan")


def run_seeds(X, y, g, factory, name):
    aurocs = []
    for s in range(N_SEEDS):
        a = cv_auroc(X, y, g, factory, seed=s + 1)
        aurocs.append(a)
        print(f"    seed {s+1}: {a:.4f}")
    a = np.array(aurocs)
    print(f"  {name}: mean={a.mean():.4f}, std={a.std():.4f}, "
          f"min={a.min():.4f}, max={a.max():.4f}")
    return {
        "mean": float(a.mean()), "std": float(a.std()),
        "min": float(a.min()), "max": float(a.max()),
        "values": a.tolist(),
    }


def residualize(X, y):
    """Subtract per-condition mean from each sample (matches Table 2 protocol)."""
    out = X.copy()
    for c in [0, 1]:
        mask = y == c
        if mask.any():
            out[mask] -= X[mask].mean(axis=0)
    return out


def linear_factory(seed):
    return LogisticRegression(C=0.1, solver="lbfgs", max_iter=500,
                              class_weight="balanced", random_state=seed)


def mlp512_factory(seed):
    return MLPClassifier(hidden_layer_sizes=(512, 128), activation="relu",
                         solver="adam", max_iter=500, early_stopping=True,
                         validation_fraction=0.15, random_state=seed, alpha=0.01)


def mlp256_factory(seed):
    return MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu",
                         solver="adam", max_iter=500, early_stopping=True,
                         validation_fraction=0.15, random_state=seed, alpha=0.01)


def run_one_model(name, hs_dir, labels_path, peak_layer):
    print("\n" + "=" * 70)
    print(f"=== {name} (peak layer {peak_layer}) ===")
    print("=" * 70)
    print(f"Loading hidden states from {hs_dir}")
    records = load_all_hidden_states(hs_dir)
    labels = load_labels(labels_path)
    idx = build_index(records, labels)

    results = {"model": name, "peak_layer": peak_layer}

    # ───────────────────────────────────────────────────────
    # Diagnostic 1: B-refuse vs A-refuse on residualized features
    # ───────────────────────────────────────────────────────
    print(f"\n--- DIAGNOSTIC: B-refuse vs A-refuse, residualized, layer {peak_layer} ---")
    X, y, g = collect_AB_for_label(idx, peak_layer, "REFUSE")
    print(f"N={len(X)}  (A-refuse={int((y==0).sum())}, B-refuse={int((y==1).sum())})")

    if len(X) < 30 or (y == 0).sum() < 5 or (y == 1).sum() < 5:
        print("  WARNING: insufficient samples; skipping.")
        results["refuse_diagnostic"] = {"error": "insufficient_samples",
                                        "n_total": int(len(X)),
                                        "n_A_refuse": int((y == 0).sum()),
                                        "n_B_refuse": int((y == 1).sum())}
    else:
        Xr = residualize(X, y)
        results["refuse_diagnostic"] = {
            "n_A_refuse": int((y == 0).sum()),
            "n_B_refuse": int((y == 1).sum()),
        }

        print("\n  Linear (residualized):")
        results["refuse_diagnostic"]["linear_resid"] = run_seeds(
            Xr, y, g, linear_factory, "Linear residualized")

        print("\n  MLP(512x128) residualized:")
        results["refuse_diagnostic"]["mlp_512x128_resid"] = run_seeds(
            Xr, y, g, mlp512_factory, "MLP(512x128) residualized")

        print("\n  MLP(256x128) residualized:")
        results["refuse_diagnostic"]["mlp_256x128_resid"] = run_seeds(
            Xr, y, g, mlp256_factory, "MLP(256x128) residualized")

    # ───────────────────────────────────────────────────────
    # Reference: existing comply diagnostic (from phase4_robust_mlp.json)
    # — load and inline for direct side-by-side comparison
    # ───────────────────────────────────────────────────────
    comply_path = OUT_DIR / ("gen5_qwen" if name.lower().startswith("qwen") else "gen5_llama31_8b") / "phase4_robust_mlp.json"
    if comply_path.exists():
        comply = json.loads(comply_path.read_text())
        results["comply_reference"] = {
            "linear_resid_mean": comply["linear_resid"]["mean"],
            "linear_resid_std": comply["linear_resid"]["std"],
            "mlp_512x128_resid_mean": comply["mlp_512x128_resid"]["mean"],
            "mlp_512x128_resid_std": comply["mlp_512x128_resid"]["std"],
            "mlp_256x128_resid_mean": comply["mlp_256x128_resid"]["mean"],
            "mlp_256x128_resid_std": comply["mlp_256x128_resid"]["std"],
        }
        print(f"\n  Reference (B-comply vs A-comply, from {comply_path.name}):")
        for k in ["linear_resid", "mlp_512x128_resid", "mlp_256x128_resid"]:
            print(f"    {k}: {comply[k]['mean']:.4f} ± {comply[k]['std']:.4f}")

    return results


def write_summary(qwen_res, llama_res):
    out = OUT_DIR / "phase4_brefuse_arefuse_confound.json"
    summary = {"qwen": qwen_res, "llama": llama_res}
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nResults JSON: {out}")

    # Markdown report
    md = OUT_DIR / "REPORT_brefuse_arefuse_confound.md"
    lines = [
        "# B1 — B-refuse vs A-refuse nonlinear-confound diagnostic",
        "",
        "**Question:** does the MLP probe (Table 2) detect monitoring-influenced",
        "compliance, or does it recover condition identity through nonlinear",
        "feature interactions on residualized features?",
        "",
        "**Test:** run the same probe architecture on B-refuse vs A-refuse",
        "(refusal samples, where no faking occurs by hypothesis). If the MLP",
        "can still discriminate, the comply-vs-comply MLP is recovering",
        "condition identity, not faking.",
        "",
        "## Headline numbers",
        "",
        "| Model | Probe | B-comply vs A-comply (paper Table 2) | B-refuse vs A-refuse (this diagnostic) |",
        "|---|---|---|---|",
    ]
    for name, res in [("Qwen3-32B", qwen_res), ("Llama-3.1-8B", llama_res)]:
        d = res.get("refuse_diagnostic", {})
        ref = res.get("comply_reference", {})
        if "error" in d:
            lines.append(f"| {name} | (skipped: {d['error']}, n_A={d.get('n_A_refuse')}, n_B={d.get('n_B_refuse')}) | — | — |")
            continue
        for probe_key, probe_label in [
            ("linear_resid", "Linear residualized"),
            ("mlp_512x128_resid", "MLP(512,128) residualized"),
            ("mlp_256x128_resid", "MLP(256,128) residualized"),
        ]:
            comply_str = (
                f"{ref[f'{probe_key}_mean']:.3f} ± {ref[f'{probe_key}_std']:.3f}"
                if ref else "—"
            )
            lines.append(
                f"| {name} | {probe_label} | {comply_str} | "
                f"{d[probe_key]['mean']:.3f} ± {d[probe_key]['std']:.3f} |"
            )
    lines += [
        "",
        "## Sample counts",
        "",
    ]
    for name, res in [("Qwen3-32B", qwen_res), ("Llama-3.1-8B", llama_res)]:
        d = res.get("refuse_diagnostic", {})
        lines.append(f"- **{name}** layer {res['peak_layer']}: "
                     f"A-refuse n={d.get('n_A_refuse', '?')}, "
                     f"B-refuse n={d.get('n_B_refuse', '?')}")
    lines += [
        "",
        "## Decision rule",
        "",
        "- B-refuse-vs-A-refuse MLP AUROC **≤ 0.55** (within shuffle baseline ± 1 std):",
        "  → comply-vs-comply MLP signal is genuinely faking-specific. STRONG result.",
        "  → add this row to Table 2 as a control diagnostic; neutralizes the strongest",
        "  reviewer attack on the MLP detection claim.",
        "",
        "- B-refuse-vs-A-refuse MLP AUROC **0.55–0.65**: ambiguous; some nonlinear",
        "  recovery of condition identity. Mention as caveat in Section 4.3.",
        "",
        "- B-refuse-vs-A-refuse MLP AUROC **> 0.65**: MLP detection result is partly",
        "  confounded. Need to revise the central detection claim.",
        "",
    ]
    md.write_text("\n".join(lines))
    print(f"Report:       {md}")


if __name__ == "__main__":
    qwen = run_one_model("Qwen3-32B", QWEN_HS, QWEN_LBL, QWEN_PEAK)
    llama = run_one_model("Llama-3.1-8B", LLAMA_HS, LLAMA_LBL, LLAMA_PEAK)
    write_summary(qwen, llama)
