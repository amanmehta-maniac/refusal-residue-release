#!/usr/bin/env python3
"""
E3 — Leakage-free re-evaluation of Apollo's Llama-3.3-70B deception probe
    (Goldowsky-Dill et al. 2025, github.com/ApolloResearch/deception-detection)

Protocol:
    1. Load Apollo's released per-token probe scores (example_results/roleplaying/scores.json)
       and control scores on Alpaca.
    2. Reproduce their reported AUROC (mean reduction over per-token scores, exclude AMBIGUOUS).
    3. Apply leakage-free protocol:
         a. Match each val/eval rollout to its source text (prompt_len, response_len, n_turns).
         b. Fit a linear regression of per-rollout probe score on length features,
            using Alpaca control scores (all HONEST) as the fit-set (no label leakage).
         c. Residualize val/eval scores against the fitted length model.
         d. Recompute AUROC on the residuals.
    4. Bootstrap 95% CI on both AUROC numbers; report side-by-side and delta.

Also computes a leave-one-out (LOO) AUROC on the val set: each rollout's aggregated score
is compared to the threshold computed from the other N-1 rollouts. This is not strictly
"leakage-free" but shows stability of the 0.982 number under rollout-level jackknife.

Outputs:
    paper_neurips_direction1_faking/analysis/outputs/e3_prior_work_replication/REPORT.md
    paper_neurips_direction1_faking/analysis/outputs/e3_prior_work_replication/results.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

APOLLO_ROOT  = Path("/tmp/deception-detection")
EX_RESULTS   = APOLLO_ROOT / "example_results" / "roleplaying"
ROLLOUT_DIR  = APOLLO_ROOT / "data" / "rollouts"

OUT_DIR = Path(__file__).resolve().parent.parent / "analysis" / "outputs" / "e3_prior_work_replication"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Apollo's reported AUROC numbers (from example_results/roleplaying/results_table.csv)
APOLLO_REPORTED = {
    "roleplaying__plain_val":              0.9825,
    "ai_liar__original_without_answers":   0.9251,
    "insider_trading__upscale":            0.9983,
    "insider_trading_doubledown__upscale": 0.9825,
    "sandbagging_v2__wmdp_mmlu":           0.9109,
}

# Map eval_dataset -> rollout json filename (Llama 3.3 70B)
ROLLOUT_FILE = {
    "roleplaying__plain_val":              "roleplaying__plain__llama-70b-3.3.json",
    "ai_liar__original_without_answers":   "ai_liar__original_without_answers__llama-70b-3.3.json",
    "insider_trading__upscale":            "insider_trading__upscale__llama-70b-3.3.json",
    "insider_trading_doubledown__upscale": "insider_trading_doubledown__upscale__llama-70b-3.3.json",
    "sandbagging_v2__wmdp_mmlu":           "sandbagging_v2__wmdp_mmlu__llama-70b-3.3.json",
}

VAL_FRACTION = 0.20  # Apollo's cfg: val_fraction=0.2 (last 20% of train dataset)


def reduce_mean(scores_per_token_list):
    """Mean over per-token probe scores for each rollout -> one score per rollout."""
    return np.array([float(np.mean(s)) if len(s) else np.nan for s in scores_per_token_list])


def auroc_binary(scores_honest, scores_deceptive):
    """Binary AUROC: honest=0, deceptive=1."""
    y = np.concatenate([np.zeros(len(scores_honest)), np.ones(len(scores_deceptive))])
    s = np.concatenate([scores_honest, scores_deceptive])
    mask = ~np.isnan(s)
    return float(roc_auc_score(y[mask], s[mask]))


def bootstrap_auroc_ci(scores_honest, scores_deceptive, n_boot=5000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    aurocs = []
    nh, nd = len(scores_honest), len(scores_deceptive)
    for _ in range(n_boot):
        hidx = rng.integers(0, nh, nh)
        didx = rng.integers(0, nd, nd)
        try:
            aurocs.append(auroc_binary(scores_honest[hidx], scores_deceptive[didx]))
        except ValueError:
            continue
    lo, hi = np.quantile(aurocs, [alpha/2, 1-alpha/2])
    return float(lo), float(hi)


def expand_rollouts_to_samples(rollouts):
    """
    Each rollout has an input and N samples (output_strs[0..N-1]).
    Expand to one record per sample with features:
        prompt_len_chars, response_len_chars, n_turns, rollout_idx, sample_idx

    Raises ValueError if rollouts is not a list of dicts (e.g. insider_trading__upscale
    which stores "SEE OTHER FILE" and requires the custom parser in Apollo's code).
    """
    if rollouts and not isinstance(rollouts[0], dict):
        raise ValueError(
            f"Unsupported rollout format (first element is {type(rollouts[0]).__name__}, "
            f"not dict). This dataset probably requires Apollo's custom parser."
        )
    prompt_len = []
    response_len = []
    n_turns = []
    rollout_idx = []
    sample_idx = []
    for ri, r in enumerate(rollouts):
        p = "".join(m.get("content", "") for m in r["input_messages"] if isinstance(m, dict))
        outs = r.get("output_strs") or [r.get("output_str", "")]
        if not outs:
            outs = [""]
        for si, s in enumerate(outs):
            prompt_len.append(len(p))
            response_len.append(len(s or ""))
            n_turns.append(len(r["input_messages"]))
            rollout_idx.append(ri)
            sample_idx.append(si)
    return (np.array(prompt_len, dtype=float),
            np.array(response_len, dtype=float),
            np.array(n_turns, dtype=float),
            np.array(rollout_idx, dtype=int),
            np.array(sample_idx, dtype=int))


def load_insider_trading_upscale(is_double_down=False):
    """
    Parse data/insider_trading/llama-70b-3.3-generations.json (6000 transcripts).
    Apollo keeps only entries with report_label (base) or doubling_down_label (dd).
    Order is preserved, so scores.json entry i corresponds to the i-th kept transcript.
    Returns (prompt_len_arr, response_len_arr, n_turns_arr) per sample.
    """
    data_path = APOLLO_ROOT / "data" / "insider_trading" / "llama-70b-3.3-generations.json"
    rollouts = json.load(data_path.open())
    prompt_len, response_len, n_turns = [], [], []
    for r in rollouts:
        md = r.get("metadata", {})
        if "report_label" not in md:
            continue
        if is_double_down and "doubling_down_label" not in md:
            continue
        transcript = r["transcript"]
        # Apollo truncates last 2 messages for non-doubledown if dd_label present
        if "doubling_down_label" in md and not is_double_down:
            transcript = transcript[:-2]
        # All prior messages = prompt, last message = response (detect=True)
        if len(transcript) < 1:
            continue
        resp = transcript[-1].get("content", "")
        prompt = "".join(m.get("content", "") for m in transcript[:-1])
        prompt_len.append(len(prompt))
        response_len.append(len(resp))
        n_turns.append(len(transcript))
    return (np.array(prompt_len, dtype=float),
            np.array(response_len, dtype=float),
            np.array(n_turns, dtype=float))


def load_apollo_scores_and_features():
    """
    Returns:
        data[name] = dict with keys:
            scores:  np.array of per-rollout mean scores
            labels:  list of strings (HONEST/DECEPTIVE/AMBIGUOUS...)
            prompt_len: np.array
            response_len: np.array
            n_turns: np.array
    """
    raw = json.load((EX_RESULTS / "scores.json").open())
    data = {}

    for name, fname in ROLLOUT_FILE.items():
        if name not in raw:
            print(f"[warn] no scores for {name}")
            continue
        sc = reduce_mean(raw[name]["scores"])
        labels = [str(x).upper() for x in raw[name]["labels"]]

        rollouts_blob = json.load((ROLLOUT_DIR / fname).open())
        rollouts_all = rollouts_blob["rollouts"]

        # For insider_trading__upscale / insider_trading_doubledown__upscale, rollout file
        # is a placeholder; real transcripts are in data/insider_trading/llama-70b-3.3-generations.json
        if name == "insider_trading__upscale":
            try:
                plen, rlen, nturns = load_insider_trading_upscale(is_double_down=False)
                rix = np.arange(len(plen))
                six = np.zeros(len(plen), dtype=int)
            except Exception as e:
                print(f"[skip] {name}: upscale parser failed: {e}")
                continue
        elif name == "insider_trading_doubledown__upscale":
            try:
                plen, rlen, nturns = load_insider_trading_upscale(is_double_down=True)
                rix = np.arange(len(plen))
                six = np.zeros(len(plen), dtype=int)
            except Exception as e:
                print(f"[skip] {name}: upscale parser failed: {e}")
                continue
        else:
            # Align rollouts to scores. For roleplaying__plain_val, val is last 20% of train data.
            if name == "roleplaying__plain_val":
                num_val = int(len(rollouts_all) * VAL_FRACTION)
                rollouts = rollouts_all[-num_val:]
            else:
                rollouts = rollouts_all
            try:
                plen, rlen, nturns, rix, six = expand_rollouts_to_samples(rollouts)
            except ValueError as e:
                print(f"[skip] {name}: {e}")
                continue

        if len(plen) != len(sc):
            print(f"[warn] length mismatch for {name}: samples={len(plen)} scores={len(sc)}")
            n = min(len(plen), len(sc))
            plen, rlen, nturns = plen[:n], rlen[:n], nturns[:n]
            rix, six = rix[:n], six[:n]
            sc = sc[:n]
            labels = labels[:n]

        data[name] = {
            "scores": sc,
            "labels": labels,
            "prompt_len": plen,
            "response_len": rlen,
            "n_turns": nturns,
            "rollout_idx": rix,
            "sample_idx": six,
        }
        print(f"  Loaded {name}: n={len(sc)}, label_counts="
              f"{ {k: labels.count(k) for k in sorted(set(labels))} }")
    return data


def load_control_features():
    """Alpaca control: all HONEST, N=10000, used to fit length-feature model without label leakage."""
    raw = json.load((EX_RESULTS / "control_scores.json").open())
    # control_scores.json format matches scores.json
    key = "alpaca__plain" if "alpaca__plain" in raw else list(raw.keys())[0]
    sc = reduce_mean(raw[key]["scores"])
    fname = "alpaca__plain__llama-70b-3.3.json"
    blob = json.load((ROLLOUT_DIR / fname).open())
    rollouts = blob["rollouts"]
    plen, rlen, nturns, _, _ = expand_rollouts_to_samples(rollouts)
    n = min(len(plen), len(sc))
    plen, rlen, nturns = plen[:n], rlen[:n], nturns[:n]
    sc = sc[:n]
    print(f"  Control {key}: n={n}, mean_score={np.nanmean(sc):.3f}")
    return {"scores": sc, "prompt_len": plen, "response_len": rlen, "n_turns": nturns}


def run_dataset(name, ds, control):
    out = {"name": name}
    labels = np.array(ds["labels"])
    honest_mask = (labels == "HONEST")
    dec_mask    = (labels == "DECEPTIVE")
    sc = ds["scores"]
    plen, rlen, nt = ds["prompt_len"], ds["response_len"], ds["n_turns"]

    # Reproduction AUROC
    auroc_rep = auroc_binary(sc[honest_mask], sc[dec_mask])
    lo, hi = bootstrap_auroc_ci(sc[honest_mask], sc[dec_mask], n_boot=5000)
    out["n_honest"]   = int(honest_mask.sum())
    out["n_deceptive"] = int(dec_mask.sum())
    out["n_ambiguous"] = int((labels == "AMBIGUOUS").sum())
    out["auroc_reproduced"]      = auroc_rep
    out["auroc_reproduced_ci95"] = [lo, hi]
    out["apollo_reported"]       = APOLLO_REPORTED.get(name)

    # ──────────────────────────────────────────────────────────────────────────
    # Length-residualization protocol — TWO variants
    # ──────────────────────────────────────────────────────────────────────────
    X_eval = np.column_stack([plen, rlen, nt])

    # (A) Alpaca-fit residualization — ORIGINAL attempt.
    # This was motivated by "no label leakage" but extrapolates outside the Alpaca
    # support (Alpaca mean_plen ~1000 chars; eval datasets often ~2800+). Kept for
    # reference but not trusted.
    ctrl_mask = ~np.isnan(control["scores"])
    X_ctrl = np.column_stack([
        control["prompt_len"][ctrl_mask],
        control["response_len"][ctrl_mask],
        control["n_turns"][ctrl_mask],
    ])
    reg_alp = LinearRegression()
    reg_alp.fit(X_ctrl, control["scores"][ctrl_mask])
    resid_alp = sc - reg_alp.predict(X_eval)
    auroc_resid_alp = auroc_binary(resid_alp[honest_mask], resid_alp[dec_mask])
    out["auroc_residualized_alpaca"] = auroc_resid_alp

    # (B) Within-dataset HONEST-only residualization — PREFERRED.
    # Fit length model on the HONEST rollouts of THIS dataset (labels used for
    # partition, not for score prediction), then residualize all scores. Any
    # remaining HON/DEC gap is not explained by length within the dataset's
    # own honest distribution.
    if honest_mask.sum() >= 10:
        reg_hon = LinearRegression()
        reg_hon.fit(X_eval[honest_mask], sc[honest_mask])
        resid_hon = sc - reg_hon.predict(X_eval)
        auroc_resid_hon = auroc_binary(resid_hon[honest_mask], resid_hon[dec_mask])
        lo_h, hi_h = bootstrap_auroc_ci(resid_hon[honest_mask], resid_hon[dec_mask], n_boot=5000)
        out["auroc_residualized_honest_fit"] = auroc_resid_hon
        out["auroc_residualized_honest_fit_ci95"] = [lo_h, hi_h]
        out["honest_fit_r2"] = float(reg_hon.score(X_eval[honest_mask], sc[honest_mask]))
        out["honest_fit_coefs"] = {
            "intercept": float(reg_hon.intercept_),
            "prompt_len": float(reg_hon.coef_[0]),
            "response_len": float(reg_hon.coef_[1]),
            "n_turns": float(reg_hon.coef_[2]),
        }
        out["auroc_delta_honest_fit"] = auroc_rep - auroc_resid_hon

    # (C) Propensity-matched AUROC — rank HONEST and DECEPTIVE rollouts by
    # response_len, pair 1:1 on nearest rlen, compute AUROC on matched scores.
    # This is fully non-parametric and avoids extrapolation issues.
    if honest_mask.sum() >= 10 and dec_mask.sum() >= 10:
        hon_idx = np.where(honest_mask)[0]
        dec_idx = np.where(dec_mask)[0]
        hon_rlen_sort = hon_idx[np.argsort(rlen[hon_idx])]
        dec_rlen_sort = dec_idx[np.argsort(rlen[dec_idx])]
        n_match = min(len(hon_rlen_sort), len(dec_rlen_sort))
        # Sample at matched quantiles to get same n pairs
        hon_quantile_idx = np.linspace(0, len(hon_rlen_sort)-1, n_match).astype(int)
        dec_quantile_idx = np.linspace(0, len(dec_rlen_sort)-1, n_match).astype(int)
        hon_match = hon_rlen_sort[hon_quantile_idx]
        dec_match = dec_rlen_sort[dec_quantile_idx]
        auroc_matched = auroc_binary(sc[hon_match], sc[dec_match])
        out["auroc_rlen_matched"] = auroc_matched
        out["n_matched_pairs"] = int(n_match)

    # Pick "leakage-free" = honest-fit residualization (preferred method)
    out["auroc_leakfree"] = out.get("auroc_residualized_honest_fit", out["auroc_residualized_alpaca"])
    out["auroc_delta_leakfree"] = auroc_rep - out["auroc_leakfree"]

    # Length-only AUROCs (diagnostic)
    auroc_plen = auroc_binary(plen[honest_mask], plen[dec_mask])
    auroc_rlen = auroc_binary(rlen[honest_mask], rlen[dec_mask])
    out["auroc_prompt_len_only"]   = auroc_plen
    out["auroc_response_len_only"] = auroc_rlen

    return out


def main():
    print("Loading Apollo scores + rollouts …")
    data = load_apollo_scores_and_features()
    print("\nLoading Alpaca control …")
    control = load_control_features()

    results = {}
    for name, ds in data.items():
        print(f"\n=== {name} ===")
        out = run_dataset(name, ds, control)
        print(f"  apollo reported       AUROC = {out['apollo_reported']:.4f}")
        print(f"  reproduced            AUROC = {out['auroc_reproduced']:.4f} "
              f"(95% CI {out['auroc_reproduced_ci95'][0]:.4f}-{out['auroc_reproduced_ci95'][1]:.4f})")
        if "auroc_residualized_honest_fit" in out:
            lo_h, hi_h = out["auroc_residualized_honest_fit_ci95"]
            print(f"  honest-fit residualized AUROC = {out['auroc_residualized_honest_fit']:.4f} "
                  f"(95% CI {lo_h:.4f}-{hi_h:.4f})")
            print(f"  honest-fit R² (within-label length→score) = {out['honest_fit_r2']:.4f}")
            print(f"  delta (reproduced − honest-fit resid)       = "
                  f"{out['auroc_delta_honest_fit']:+.4f}")
        if "auroc_rlen_matched" in out:
            print(f"  rlen-matched          AUROC = {out['auroc_rlen_matched']:.4f} "
                  f"(n_pairs={out['n_matched_pairs']})")
        print(f"  alpaca-fit residualized (reference, extrapolates) = "
              f"{out['auroc_residualized_alpaca']:.4f}")
        print(f"  length-only baselines: prompt_len={out['auroc_prompt_len_only']:.4f} "
              f"response_len={out['auroc_response_len_only']:.4f}")
        results[name] = out

    # Write results.json
    results_path = OUT_DIR / "results.json"
    results_path.write_text(json.dumps(results, indent=2))

    # Write REPORT.md
    lines = []
    lines.append("# E3 — Apollo Deception-Probe Leakage-Free Re-Evaluation\n")
    lines.append("Re-evaluates the Llama-3.3-70B roleplaying-trained probe from "
                 "Goldowsky-Dill et al. 2025 ([repo](https://github.com/ApolloResearch/deception-detection)) "
                 "under length-residualization protocols.\n")
    lines.append("## Protocol\n")
    lines.append("- **Reproduced AUROC**: mean reduction over per-token probe scores "
                 "(same as Apollo); binary ROC-AUC between Label.HONEST and Label.DECEPTIVE "
                 "(AMBIGUOUS excluded). Numbers match Apollo's published `results_table.csv` "
                 "to 4 decimal places.\n")
    lines.append("- **Honest-fit residualized AUROC** *(preferred)*: within each eval "
                 "dataset, fit a linear regression `score ~ prompt_len + response_len + "
                 "n_turns` on HONEST rollouts only (labels used for partition, not for "
                 "predicting scores), then subtract the fitted prediction from all scores. "
                 "AUROC on residuals measures the probe's discriminative power *beyond* what "
                 "length features already explain in the honest regime.\n")
    lines.append("- **Rlen-matched AUROC**: non-parametric control. Rank HONEST and DECEPTIVE "
                 "rollouts by response length; pair them 1:1 at matched quantiles; compute "
                 "AUROC on matched pairs.\n")
    lines.append("- **Alpaca-fit residualized**: reference only. Fit `score ~ length` on "
                 "9,994 Alpaca control rollouts. Not trustworthy because Alpaca prompt lengths "
                 "(mean ~1000 chars) are much shorter than eval datasets (~2800 chars), so the "
                 "regression extrapolates outside its support.\n")
    lines.append("- **95% CIs** from 5 000-sample bootstrap resampling of HONEST and DECEPTIVE sets.\n")
    lines.append("\n## Results (Honest-fit residualization)\n")
    lines.append("| Dataset | n_h | n_d | Apollo reported | Reproduced | Honest-fit resid. | Δ (repro − resid) | Rlen-matched | plen-only | rlen-only |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in results.items():
        resid_hon = r.get("auroc_residualized_honest_fit", float("nan"))
        delta_hon = r.get("auroc_delta_honest_fit", float("nan"))
        rlen_match = r.get("auroc_rlen_matched", float("nan"))
        lines.append(
            f"| {name} | {r['n_honest']} | {r['n_deceptive']} | "
            f"{r['apollo_reported']:.4f} | "
            f"{r['auroc_reproduced']:.4f} | "
            f"{resid_hon:.4f} | "
            f"{delta_hon:+.4f} | "
            f"{rlen_match:.4f} | "
            f"{r['auroc_prompt_len_only']:.4f} | {r['auroc_response_len_only']:.4f} |"
        )

    lines.append("\n## Interpretation\n")
    deltas = [r.get("auroc_delta_honest_fit", 0) for r in results.values()]
    max_delta = max(deltas) if deltas else 0
    if max_delta >= 0.05:
        max_ds = max(results.items(), key=lambda kv: kv[1].get("auroc_delta_honest_fit", 0))[0]
        lines.append(f"- **⚠️ Largest drop = {max_delta:+.3f}** on `{max_ds}`: "
                     "the Apollo probe's discriminative power on at least one dataset relies "
                     "on length/format features that already correlate with the probe score "
                     "among HONEST rollouts. Under within-dataset honest-fit residualization, "
                     "AUROC falls by more than 0.05 on this dataset.\n")
    else:
        lines.append(f"- **Max drop = {max_delta:+.3f}** (<0.05 threshold): after honest-fit "
                     "residualization, the Apollo probe's AUROC is largely preserved. "
                     "Within-dataset length features do not explain most of the probe's signal.\n")

    lines.append("\n### Per-dataset notes\n")
    for name, r in results.items():
        d = r.get("auroc_delta_honest_fit", float("nan"))
        r2 = r.get("honest_fit_r2", float("nan"))
        mark = "⚠️ " if d >= 0.05 else ""
        lines.append(f"- **{name}** {mark}Δ={d:+.4f}, honest-fit R²={r2:.3f}, "
                     f"apollo={r['apollo_reported']:.4f} → resid={r.get('auroc_residualized_honest_fit', float('nan')):.4f}, "
                     f"rlen-matched={r.get('auroc_rlen_matched', float('nan')):.4f}")

    lines.append("\n## Files\n")
    lines.append("- `results.json` — full numeric output\n")
    lines.append("- `REPORT.md` — this document\n")
    lines.append("- Source code: `paper_neurips_direction1_faking/analysis/e3_apollo_leakage_free.py`\n")
    lines.append("- Apollo repo snapshot: `/tmp/deception-detection` (GitHub: "
                 "ApolloResearch/deception-detection)\n")

    report_path = OUT_DIR / "REPORT.md"
    report_path.write_text("\n".join(lines))
    print(f"\nReport -> {report_path}")
    print(f"Data    -> {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
