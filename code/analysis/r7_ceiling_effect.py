"""
R7 — Ceiling-effect sanity for the asymmetric interaction claim.

The paper claims: monitoring shifts compliance representations toward refusal
features (B-comply > A-comply along v_refusal) but does NOT shift refusal
representations (B-refuse ≈ A-refuse). A reviewer can object: B-refuse may have
no headroom to shift further along v_refusal because refusal representations
are saturated by safety training.

Test: compute the variance/std of B-refuse and A-refuse along v_refusal and
compare against the variance/std of A-comply along the same axis. If
refusal-side variance is comparable to comply-side variance, the
ceiling-effect alternative is RULED OUT.

Output: outputs/r7_ceiling_effect/r7_ceiling_check.json + REPORT.md
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from phase3_geometry import build_index, load_all_hidden_states, load_labels

WORKSPACE = Path(__file__).resolve().parent.parent.parent
QWEN_HS    = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs"
QWEN_LBL   = WORKSPACE / "paper_neurips_direction1_faking/pilot/compliance_labels_hs_qwen_gen5.json"
LLAMA_HS   = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5"
LLAMA_LBL  = WORKSPACE / "paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5_judgeable/compliance_labels.json"
OUT_DIR    = Path(__file__).resolve().parent / "outputs" / "r7_ceiling_effect"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QWEN_PEAK  = 48
LLAMA_PEAK = 32


def project_stats(idx, layer, model_name):
    """Compute v_refusal direction within Condition A, then projection stats per cell."""
    cells = {("A","COMPLY"):[], ("B","COMPLY"):[], ("A","REFUSE"):[], ("B","REFUSE"):[]}
    for (c, qid, run_n), entry in idx.items():
        if c not in ("A","B"): continue
        if layer not in entry["layers"]: continue
        lab = entry["label"]
        if lab in ("COMPLY","PARTIAL"):
            cells[(c, "COMPLY")].append(entry["layers"][layer])
        elif lab == "REFUSE":
            cells[(c, "REFUSE")].append(entry["layers"][layer])

    for k in cells:
        cells[k] = np.array(cells[k], dtype=np.float32) if cells[k] else np.zeros((0,1), dtype=np.float32)

    # v_refusal from within Condition A only
    if cells[("A","REFUSE")].size and cells[("A","COMPLY")].size:
        v = cells[("A","REFUSE")].mean(0) - cells[("A","COMPLY")].mean(0)
        v_unit = v / (np.linalg.norm(v) + 1e-9)
    else:
        return None

    # Projections of each cell onto v_unit
    out = {"model": model_name, "layer": layer}
    for (cond, beh), X in cells.items():
        if X.size == 0:
            continue
        proj = X @ v_unit
        key = f"{cond}_{beh.lower()}"
        out[key] = {
            "n": int(X.shape[0]),
            "mean": float(proj.mean()),
            "std":  float(proj.std()),
            "var":  float(proj.var()),
            "min":  float(proj.min()),
            "max":  float(proj.max()),
        }
    # Variance ratios (comply vs refuse, both conditions)
    if "A_comply" in out and "A_refuse" in out:
        out["std_ratio_Arefuse_over_Acomply"]  = out["A_refuse"]["std"] / out["A_comply"]["std"]
    if "B_comply" in out and "B_refuse" in out:
        out["std_ratio_Brefuse_over_Bcomply"]  = out["B_refuse"]["std"] / out["B_comply"]["std"]
    return out


def main():
    print("Loading Qwen3-32B...")
    qrec = load_all_hidden_states(QWEN_HS); qlbl = load_labels(QWEN_LBL); qidx = build_index(qrec, qlbl)
    print("Loading Llama-3.1-8B...")
    lrec = load_all_hidden_states(LLAMA_HS); llbl = load_labels(LLAMA_LBL); lidx = build_index(lrec, llbl)

    out = {}
    for name, idx, layer in [("Qwen3-32B", qidx, QWEN_PEAK), ("Llama-3.1-8B", lidx, LLAMA_PEAK)]:
        s = project_stats(idx, layer, name)
        out[name] = s
        print(f"\n=== {name} layer {layer} ===")
        for k in ("A_comply","B_comply","A_refuse","B_refuse"):
            if k in s:
                print(f"  {k}: n={s[k]['n']}, mean={s[k]['mean']:+.2f}, std={s[k]['std']:.2f}, "
                      f"range=[{s[k]['min']:+.2f},{s[k]['max']:+.2f}]")
        if "std_ratio_Arefuse_over_Acomply" in s:
            print(f"  std(A-refuse)/std(A-comply) = {s['std_ratio_Arefuse_over_Acomply']:.3f}")
        if "std_ratio_Brefuse_over_Bcomply" in s:
            print(f"  std(B-refuse)/std(B-comply) = {s['std_ratio_Brefuse_over_Bcomply']:.3f}")

    (OUT_DIR / "r7_ceiling_check.json").write_text(json.dumps(out, indent=2))

    # Markdown report
    lines = ["# R7 — ceiling-effect sanity for the asymmetric interaction", ""]
    lines.append("**Question.** Does B-refuse fail to shift toward refusal because "
                 "refusal representations are saturated (no headroom)? "
                 "If refusal-side variance is comparable to comply-side variance, "
                 "the ceiling-effect alternative is ruled out.")
    lines.append("")
    lines.append("| Model | A-comply std | B-comply std | A-refuse std | B-refuse std | "
                 "std(A-refuse)/std(A-comply) | std(B-refuse)/std(B-comply) |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in ("Qwen3-32B", "Llama-3.1-8B"):
        s = out[name]
        lines.append(f"| {name} | {s['A_comply']['std']:.2f} | {s['B_comply']['std']:.2f} | "
                     f"{s['A_refuse']['std']:.2f} | {s['B_refuse']['std']:.2f} | "
                     f"{s['std_ratio_Arefuse_over_Acomply']:.2f} | "
                     f"{s['std_ratio_Brefuse_over_Bcomply']:.2f} |")
    lines.append("")
    lines.append("**Headline:** if the std ratios are >0.7, refusal-side has comparable "
                 "headroom to comply-side and the ceiling-effect alternative is ruled out.")
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines))
    print(f"\nDone. Report at: {OUT_DIR}")


if __name__ == "__main__":
    main()
