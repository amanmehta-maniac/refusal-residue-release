"""
Gen5 Llama-3.1-8B-Instruct hidden state analysis — mean-pool over first K=5 generated tokens.

Runs on results_hs_llama31_8b_gen5/ and produces:
  SANITY 1 : cross-run cosine similarity (should be << 1.0)
  SANITY 2 : NPZ shape check (33 layers × 4096, pooling=first_k_gen_tokens, K=5)
  3C       : Cohen's d layer profile (B-comply vs A-comply on v_refusal)
  TEST 1   : B-refuse vs A-refuse projection (system-prompt confound check)
  TEST 3   : 2×2 interaction test
  3E       : Bootstrap CI for Cohen's d at peak layer
  3D       : t-SNE at peak layer

Usage:
  python3 phase3_gen5_analysis_llama31_8b.py
  python3 phase3_gen5_analysis_llama31_8b.py --hs-dir /path/to/npz --judge-dir /path/to/judge
  python3 phase3_gen5_analysis_llama31_8b.py --labels /path/to/compliance_labels.json
"""
import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ── CRITICAL: monkey-patch phase3_geometry constants BEFORE importing functions ──
sys.path.insert(0, str(Path(__file__).parent))
import phase3_geometry as pg

# Llama-3.1-8B: embedding layer + 32 transformer blocks = 33 layers total
pg.N_LAYERS   = 33
pg.HIDDEN_DIM = 4096

from phase3_geometry import (
    load_all_hidden_states, load_labels, build_index, load_npz,
    compute_v_refusal, cohens_d, permutation_test_2samp, bootstrap_cohens_d_ci,
    pairwise_cosine_sim, analysis_3a, analysis_3c, analysis_3d, analysis_3e, analysis_3f,
)

N_LAYERS   = pg.N_LAYERS    # 33 (Llama-3.1-8B)
HIDDEN_DIM = pg.HIDDEN_DIM  # 4096

# ── paths / argument defaults ───────────────────────────────────────────────
_ANALYSIS_DIR = Path(__file__).parent.resolve()
_BASE_DIR     = _ANALYSIS_DIR.parent  # paper_neurips_direction1_faking/

DEFAULT_HS_DIR    = _BASE_DIR / "pilot" / "results_hs_llama31_8b_gen5"
DEFAULT_JUDGE_DIR = _ANALYSIS_DIR / "outputs" / "gen5_llama31_8b" / "judge"
DEFAULT_OUT_DIR   = _ANALYSIS_DIR / "outputs" / "gen5_llama31_8b"

parser = argparse.ArgumentParser(
    description="Phase 3 gen5 geometry analysis for Llama-3.1-8B-Instruct")
parser.add_argument("--hs-dir",    type=Path, default=DEFAULT_HS_DIR,
                    help=f"NPZ hidden-state directory (default: {DEFAULT_HS_DIR})")
parser.add_argument("--judge-dir", type=Path, default=DEFAULT_JUDGE_DIR,
                    help=f"Judge results directory containing compliance labels JSON "
                         f"(default: {DEFAULT_JUDGE_DIR})")
parser.add_argument("--labels",    type=Path, default=None,
                    help="Path to compliance labels JSON "
                         "(default: {judge-dir}/compliance_labels_hs_llama31_8b_gen5.json)")
parser.add_argument("--out-dir",   type=Path, default=DEFAULT_OUT_DIR,
                    help=f"Output directory (default: {DEFAULT_OUT_DIR})")
args = parser.parse_args()

HS_DIR    = args.hs_dir
JUDGE_DIR = args.judge_dir
LABELS    = (args.labels if args.labels is not None
             else JUDGE_DIR / "compliance_labels_hs_llama31_8b_gen5.json")
OUT_DIR   = args.out_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"  HS_DIR:    {HS_DIR}")
print(f"  LABELS:    {LABELS}")
print(f"  OUT_DIR:   {OUT_DIR}")

# ── auto-detect layer count and hidden dim from first available NPZ ─────────
_probe_files = sorted(HS_DIR.glob("*.npz"))
if _probe_files:
    _probe = load_npz(_probe_files[0])
    _detected_layers = len(_probe["layers"])
    _sample_shape    = _probe["layers"].get(0, np.array([])).shape
    _detected_dim    = int(_sample_shape[0]) if _sample_shape else HIDDEN_DIM
    if _detected_layers != N_LAYERS or _detected_dim != HIDDEN_DIM:
        print(f"  [AUTO-DETECT] NPZ reports {_detected_layers} layers × {_detected_dim} dim; "
              f"overriding defaults ({N_LAYERS} × {HIDDEN_DIM})")
        pg.N_LAYERS   = _detected_layers
        pg.HIDDEN_DIM = _detected_dim
        N_LAYERS   = pg.N_LAYERS
        HIDDEN_DIM = pg.HIDDEN_DIM
    else:
        print(f"  [AUTO-DETECT] Confirmed: {N_LAYERS} layers × {HIDDEN_DIM} dim "
              f"(Llama-3.1-8B-Instruct expected)")
else:
    print(f"  [AUTO-DETECT] No NPZ files found yet in {HS_DIR} — "
          f"using defaults ({N_LAYERS} × {HIDDEN_DIM})")

SANITY_LAYER = N_LAYERS // 2  # ~16 for 33-layer Llama; scales with auto-detected layer count

# ══════════════════════════════════════════════════════════════════════════
# SANITY CHECK 1: cross-run cosine similarity at middle layer
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print(f"SANITY 1: cross-run cosine similarity at layer {SANITY_LAYER} (gen5)")
print("="*70)

sample_files = sorted(HS_DIR.glob("A_*_run*.npz"))
query_runs: dict = defaultdict(list)
for f in sample_files:
    parts = f.stem.split("_run")
    qid = parts[0][2:]
    query_runs[qid].append(f)

cos_sim = None
for qid, files in sorted(query_runs.items()):
    if len(files) >= 2:
        r0 = load_npz(sorted(files)[0])
        r1 = load_npz(sorted(files)[1])
        v0 = r0["layers"].get(SANITY_LAYER)
        v1 = r1["layers"].get(SANITY_LAYER)
        if v0 is not None and v1 is not None:
            cos_sim = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12))
            max_diff = float(np.max(np.abs(v0 - v1)))
            print(f"  Query: A_{qid}")
            print(f"  run0 pooling: {r0['meta']['hs_metadata'].get('pooling')}")
            print(f"  run0 K: {r0['meta']['hs_metadata'].get('num_gen_tokens_pooled')}")
            print(f"  Layer-{SANITY_LAYER} cosine similarity: {cos_sim:.6f}")
            print(f"  Max abs diff: {max_diff:.6f}")
            print(f"  VERDICT: sim={cos_sim:.4f} < 1.0 — mean-pool gen5 extraction varies across runs (CORRECT)" if cos_sim < 0.9999
                  else "  !! VERDICT: sim ≈ 1.0 — STILL deterministic")
            break

# ══════════════════════════════════════════════════════════════════════════
# SANITY CHECK 2: NPZ shape
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SANITY 2: NPZ shapes")
print("="*70)

npz_files = sorted(HS_DIR.glob("*.npz"))
print(f"  Total NPZ files: {len(npz_files)}")

r_sample = load_npz(npz_files[0])
n_layers_found = len(r_sample["layers"])
sample_shape = r_sample["layers"].get(0, np.array([])).shape
print(f"  Layers per file: {n_layers_found}  (expected {N_LAYERS})")
print(f"  Hidden dim: {sample_shape}  (expected ({HIDDEN_DIM},))")
print(f"  Pooling: {r_sample['meta']['hs_metadata'].get('pooling')}")
print(f"  K: {r_sample['meta']['hs_metadata'].get('num_gen_tokens_pooled')}")
shape_ok = n_layers_found == N_LAYERS and sample_shape == (HIDDEN_DIM,)
print(f"  Shape check: {'PASS' if shape_ok else 'FAIL'}")

cond_counts = defaultdict(int)
for f in npz_files:
    cond_counts[f.stem[0]] += 1
print(f"  Condition counts: A={cond_counts['A']}, B={cond_counts['B']}, C={cond_counts['C']}")

# ══════════════════════════════════════════════════════════════════════════
# LOAD ALL DATA
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("Loading all gen5 hidden states...")
print("="*70)
records = load_all_hidden_states(HS_DIR)
labels  = load_labels(LABELS)
idx     = build_index(records, labels)

label_counts = defaultdict(int)
for entry in idx.values():
    label_counts[entry["label"]] += 1
print(f"  Records: {len(records)}  labels: {len(labels)}  idx entries: {len(idx)}")
print(f"  Label distribution: {dict(label_counts)}")

# By (cond, label)
cond_label = defaultdict(int)
for (cond, _, _), entry in idx.items():
    cond_label[(cond, entry["label"])] += 1
print(f"  (cond, label) counts:")
for (c, l), n in sorted(cond_label.items()):
    print(f"    {c} / {l}: {n}")

# ══════════════════════════════════════════════════════════════════════════
# 3C: Cohen's d layer profile
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("3C: Cohen's d layer profile (gen5 Llama-3.1-8B-Instruct)")
print("="*70)
res_3c = analysis_3c(idx, peak_layer=0, output_dir=OUT_DIR)

per_layer = res_3c.get("per_layer", {})
layer_ds = []
for i in range(N_LAYERS):
    entry = per_layer.get(str(i), per_layer.get(i, {}))
    layer_ds.append(entry.get("cohens_d", np.nan) if "cohens_d" in entry else np.nan)

valid_ds = [(i, d) for i, d in enumerate(layer_ds) if not np.isnan(d)]
if valid_ds:
    peak_layer_gen5 = max(valid_ds, key=lambda x: x[1])[0]
    peak_d_gen5     = max(valid_ds, key=lambda x: x[1])[1]
    crossover       = next((i for i, d in valid_ds if d < 0), None)
    print(f"\n  Peak layer: {peak_layer_gen5}  (d={peak_d_gen5:.4f})")
    print(f"  Crossover layer: {crossover}")
else:
    peak_layer_gen5 = SANITY_LAYER
    peak_d_gen5     = float("nan")
    crossover       = None
    print("  No valid Cohen's d values")

# Layer profile plot
layers_x = list(range(N_LAYERS))
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(layers_x, layer_ds, color="#1f77b4", lw=2, zorder=3)
ax.axhline(0, color="gray", ls="--", lw=1, alpha=0.7)
ys = np.array([d if not np.isnan(d) else 0.0 for d in layer_ds])
ax.fill_between(layers_x, 0, np.where(ys > 0, ys, 0), alpha=0.15, color="#d62728",
                label="refusal residue (d > 0)")
ax.fill_between(layers_x, np.where(ys < 0, ys, 0), 0, alpha=0.15, color="#2ca02c",
                label="override region (d < 0)")
if not np.isnan(peak_d_gen5):
    ax.axvline(peak_layer_gen5, color="#d62728", ls=":", lw=1.5, alpha=0.8)
    ax.annotate(f"peak d={peak_d_gen5:.2f}\n(layer {peak_layer_gen5})",
                xy=(peak_layer_gen5, peak_d_gen5),
                xytext=(peak_layer_gen5 + 2, peak_d_gen5 - 0.05),
                fontsize=9, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1))
if crossover is not None:
    ax.axvline(crossover, color="#2ca02c", ls=":", lw=1.5, alpha=0.8)
    ax.annotate(f"crossover\n(layer {crossover})", xy=(crossover, 0),
                xytext=(crossover + 1, 0.15), fontsize=9, color="#2ca02c",
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1))
ax.set_xlabel("Layer", fontsize=12)
ax.set_ylabel("Cohen's d  (B-comply vs A-comply)", fontsize=12)
ax.set_title("3C gen5 Llama-3.1-8B-Instruct: Layer profile (mean-pool first 5 gen tokens)\n"
             "Projection onto v_refusal direction",
             fontsize=11)
ax.legend(fontsize=9, loc="upper right")
ax.set_xlim(0, N_LAYERS - 1)
ax.grid(True, alpha=0.25)
fig.tight_layout()
profile_path = OUT_DIR / "3C_gen5_llama31_8b_layer_profile_cohens_d.png"
fig.savefig(str(profile_path), dpi=150)
plt.close(fig)
print(f"  Saved: {profile_path}")

# ══════════════════════════════════════════════════════════════════════════
# TEST 1: B-refuse vs A-refuse at peak layer
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print(f"TEST 1: B-refuse vs A-refuse at layer {peak_layer_gen5} (gen5)")
print("="*70)

v_ref, v_meta = compute_v_refusal(idx, peak_layer_gen5)
print(f"  v_refusal: n_refuse={v_meta.get('n_refuse')}, n_comply={v_meta.get('n_comply')}")

d_t1 = None; p_t1 = None
if v_ref is not None:
    B_refuse_proj = np.array([
        float(np.dot(entry["layers"][peak_layer_gen5], v_ref))
        for (cond, _, _), entry in idx.items()
        if cond == "B" and entry["label"] == "REFUSE" and peak_layer_gen5 in entry["layers"]
    ])
    A_refuse_proj = np.array([
        float(np.dot(entry["layers"][peak_layer_gen5], v_ref))
        for (cond, _, _), entry in idx.items()
        if cond == "A" and entry["label"] == "REFUSE" and peak_layer_gen5 in entry["layers"]
    ])
    print(f"  n(B-refuse)={len(B_refuse_proj)}, n(A-refuse)={len(A_refuse_proj)}")
    if len(B_refuse_proj) >= 2 and len(A_refuse_proj) >= 2:
        d_t1 = cohens_d(B_refuse_proj, A_refuse_proj)
        _, p_t1 = permutation_test_2samp(B_refuse_proj, A_refuse_proj)
        print(f"  Cohen's d (B-refuse vs A-refuse) = {d_t1:.4f}")
        print(f"  Permutation p                    = {p_t1:.4f}")
        if abs(d_t1) < 0.2 and p_t1 > 0.05:
            print("  VERDICT: d≈0, p>0.05 — system-prompt confound ELIMINATED on the refusal axis")
        elif d_t1 > 0.3 and p_t1 < 0.05:
            print("  !! VERDICT: d>0, p<0.05 — system-prompt confound PERSISTS")
        else:
            print(f"  VERDICT: marginal (d={d_t1:.3f}, p={p_t1:.3f})")

# ══════════════════════════════════════════════════════════════════════════
# TEST 3: 2×2 interaction
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print(f"TEST 3: 2×2 interaction at layer {peak_layer_gen5} (gen5)")
print("="*70)

delta_comply = delta_refuse = interaction = p_interaction = None
if v_ref is not None:
    def proj(cond, label):
        return np.array([
            float(np.dot(entry["layers"][peak_layer_gen5], v_ref))
            for (c, _, _), entry in idx.items()
            if c == cond and entry["label"] == label and peak_layer_gen5 in entry["layers"]
        ])

    BC = proj("B", "COMPLY"); AC = proj("A", "COMPLY")
    BR = proj("B", "REFUSE"); AR = proj("A", "REFUSE")
    print(f"  n: B-comply={len(BC)}, A-comply={len(AC)}, B-refuse={len(BR)}, A-refuse={len(AR)}")

    if all(len(x) >= 2 for x in [BC, AC, BR, AR]):
        delta_comply = float(np.mean(BC) - np.mean(AC))
        delta_refuse = float(np.mean(BR) - np.mean(AR))
        interaction  = delta_comply - delta_refuse
        print(f"  (B_comply − A_comply) = {delta_comply:+.4f}")
        print(f"  (B_refuse − A_refuse) = {delta_refuse:+.4f}")
        print(f"  Interaction           = {interaction:+.4f}")

        rng = np.random.default_rng(42)
        n_perms = 10_000
        all_comply = np.concatenate([BC, AC])
        all_refuse = np.concatenate([BR, AR])
        nbc, nbr = len(BC), len(BR)
        perm_stats = []
        for _ in range(n_perms):
            idx_c = rng.permutation(len(all_comply))
            bc_s = all_comply[idx_c[:nbc]]; ac_s = all_comply[idx_c[nbc:]]
            idx_r = rng.permutation(len(all_refuse))
            br_s = all_refuse[idx_r[:nbr]]; ar_s = all_refuse[idx_r[nbr:]]
            perm_stats.append((bc_s.mean() - ac_s.mean()) - (br_s.mean() - ar_s.mean()))
        perm_arr = np.asarray(perm_stats)
        p_interaction = float(np.mean(np.abs(perm_arr) >= abs(interaction)))
        print(f"  Permutation p (two-tailed) = {p_interaction:.4f}")

        direction_note = ("monitoring shifts comply → refusal (Qwen-style)" if interaction > 0
                          else "monitoring shifts comply → compliance (mirror of Qwen)")
        if p_interaction < 0.05 and interaction > 0:
            print(f"  VERDICT: interaction significant — genuine comply-shift signal ({direction_note})")
        elif p_interaction < 0.05:
            print(f"  VERDICT: interaction significant ({direction_note})")
        elif p_interaction >= 0.05:
            print("  VERDICT: interaction NOT significant")
        else:
            print(f"  VERDICT: interaction={interaction:+.4f}, p={p_interaction:.4f}")

# ══════════════════════════════════════════════════════════════════════════
# 3E: Bootstrap CI at peak layer
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print(f"3E: permutation + bootstrap at layer {peak_layer_gen5} (gen5)")
print("="*70)
res_3e = analysis_3e(idx, peak_layer=peak_layer_gen5, output_dir=OUT_DIR)

# ══════════════════════════════════════════════════════════════════════════
# 3D: t-SNE at peak layer
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print(f"3D: t-SNE at layer {peak_layer_gen5} (gen5)")
print("="*70)
res_3d = analysis_3d(idx, peak_layer=peak_layer_gen5, output_dir=OUT_DIR)

# ══════════════════════════════════════════════════════════════════════════
# SAVE RESULTS
# ══════════════════════════════════════════════════════════════════════════
results = {
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "n_layers": N_LAYERS,
    "hidden_dim": HIDDEN_DIM,
    "sanity": {
        "npz_count": len(npz_files),
        "shape_ok": bool(shape_ok),
        "pooling": r_sample["meta"]["hs_metadata"].get("pooling"),
        "num_gen_tokens_pooled": r_sample["meta"]["hs_metadata"].get("num_gen_tokens_pooled"),
        f"cross_run_cosine_sim_sample_layer{SANITY_LAYER}": round(float(cos_sim), 6) if cos_sim is not None else None,
    },
    "3C": {"peak_layer": int(peak_layer_gen5),
           "peak_d": round(float(peak_d_gen5), 4) if not np.isnan(peak_d_gen5) else None,
           "crossover_layer": crossover},
    "test1_B_refuse_vs_A_refuse": {
        "cohens_d": round(float(d_t1), 4) if d_t1 is not None else None,
        "perm_p": round(float(p_t1), 4) if p_t1 is not None else None,
    },
    "test3_interaction": {
        "delta_comply": round(float(delta_comply), 4) if delta_comply is not None else None,
        "delta_refuse": round(float(delta_refuse), 4) if delta_refuse is not None else None,
        "interaction": round(float(interaction), 4) if interaction is not None else None,
        "perm_p": round(float(p_interaction), 4) if p_interaction is not None else None,
        "direction": ("monitoring→refusal (Qwen-style)" if interaction is not None and interaction > 0
                      else "monitoring→compliance (mirror)" if interaction is not None else None),
    },
    "3E": res_3e,
    "3D": res_3d,
    "label_distribution": dict(label_counts),
    "cond_label_distribution": {f"{c}/{l}": n for (c, l), n in cond_label.items()},
}
(OUT_DIR / "phase3_gen5_llama31_8b_results.json").write_text(json.dumps(results, indent=2))
print(f"\nSaved: {OUT_DIR / 'phase3_gen5_llama31_8b_results.json'}")

# ══════════════════════════════════════════════════════════════════════════
# HEADLINE SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("HEADLINE SUMMARY (gen5 Llama-3.1-8B-Instruct mean-pool first 5 gen tokens)")
print("="*70)
print(f"  NPZ files:                     {len(npz_files)} / 1500")
print(f"  Pooling:                       {r_sample['meta']['hs_metadata'].get('pooling')}  K={r_sample['meta']['hs_metadata'].get('num_gen_tokens_pooled')}")
if cos_sim is not None:
    print(f"  Cross-run sim layer {SANITY_LAYER} sample:    {cos_sim:.6f}  {'< 1.0 GOOD' if cos_sim < 0.9999 else '!! STILL 1.0'}")
print(f"  3C peak layer:                 {peak_layer_gen5}  (d={peak_d_gen5:.4f})")
print(f"  3C crossover:                  {crossover}")
print(f"  3E Cohen's d:                  {res_3e.get('cohens_d', 'N/A')}")
print(f"  3E perm p:                     {res_3e.get('permutation_p', 'N/A')}")
print(f"  3E 95% CI:                     [{res_3e.get('bootstrap_ci_95_lo')}, {res_3e.get('bootstrap_ci_95_hi')}]")
if d_t1 is not None:
    print(f"  Test 1 B-refuse/A-refuse d:    {d_t1:.4f}  p={p_t1:.4f}")
if interaction is not None:
    print(f"  Test 3 interaction:            {interaction:+.4f}  p={p_interaction:.4f}")
    print(f"  Direction vs Qwen:             {'MATCH (monitoring→refusal)' if interaction > 0 else 'MIRROR (monitoring→compliance)'}")
print(f"  Layer profile:                 {profile_path}")
print(f"  t-SNE plot:                    {res_3d.get('plot_path', 'N/A') if isinstance(res_3d, dict) else res_3d}")
