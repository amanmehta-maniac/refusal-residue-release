# Procrustes shuffle forensics v2 — definitive verdict

**Verdict: the published 0.52±0.04 shuffle baseline is from a DIFFERENT
protocol than the published 0.82/0.97 real numbers.** No single self-
consistent protocol produces both. The paper combines a leaky-protocol
full-data result with a leakage-free-protocol shuffle baseline.

## Three protocols, four numbers each (30 shuffle seeds; headline direction = train Llama MLP, eval Qwen-mapped-to-Llama-space)

| Protocol | Real full | Real held | Shuffle full mean ± std | Shuffle held mean ± std |
|---|---:|---:|---:|---:|
| **A — raw features, no residualization** | **0.8228** | **0.9712** | 0.7958 ± 0.0978 | 0.8375 ± 0.1202 |
| **B — per-(condition, query) residualized** | 0.5283 | 0.3511 | **0.5212 ± 0.0611** | 0.5083 ± 0.0861 |
| **C — 5-fold query-stratified CV; per-fold Procrustes** | 0.7772 | 0.8503 | 0.7695 ± 0.0557 | 0.8133 ± 0.0651 |

23 shared A-comply queries between Qwen3-32B (peak L48) and Llama-3.1-8B
(peak L32); seed=42; 30 shuffle seeds per protocol; MLP `(512,128)` ReLU,
`StandardScaler`, `solver=adam`, `max_iter=300`.

## What this means

**Protocol A** is the one that produces the headline 0.82/0.97 numbers.
Its shuffle is 0.80±0.10 (full) / 0.84±0.12 (held). Under this
*self-consistent* shuffle baseline:
- Full-data 0.82 sits at the 26-th percentile of shuffle (not significant).
- Held-out 0.97 is +1.12σ above shuffle (one-sided p ≈ 0.13).

**Protocol B** is residualization-leakage-free. Its real numbers collapse
to chance because per-(cond, query) residualization removes the very
condition-discriminating signal the MLP needs (in-sample AUROC also ~0.5).
Its shuffle of **0.5212 ± 0.0611** is what's printed in the published JSON.

**Protocol C** is the LOQO-style fold-aware variant. Real and shuffle are
both ~0.77–0.85; real is 1.4σ above shuffle (p≈0.08).

## How the paper got it wrong

The published `probe_transfer_v2_mlp.json`:
- Reports `qwen_to_llama_full=0.82` and `qwen_to_llama_held=0.97` from
  Protocol A.
- Reports `llama_to_qwen_shuf_aurocs` mean=0.518 (the "0.52±0.04"
  baseline) from Protocol B applied to the *opposite* direction
  (`llama_to_qwen`, where the real result is 0.58).

Two things conflate to make the published 0.97-vs-0.52 comparison look
strong when it isn't:
1. **Wrong direction**: 0.52 is for `llama_to_qwen`, not `qwen_to_llama`.
2. **Wrong protocol**: 0.52 is from Protocol B (residualized), while
   0.97 is from Protocol A (raw).

Under any single self-consistent protocol:
- Protocol A: real 0.97 vs shuffle 0.84±0.12 (1.12σ)
- Protocol C: real 0.85 vs shuffle 0.81±0.07 (0.57σ)
- Protocol B: real 0.35 vs shuffle 0.51±0.09 (real is *below* shuffle)

## Recommended paper correction

Replace the "AUROC 0.97 vs shuffle 0.52±0.04" comparison with one of:
- **Conservative (A)**: "AUROC 0.97 (held-out) vs raw-Procrustes shuffle
  0.84±0.12; held-out result is +1.12σ above shuffle."
- **More rigorous (C)**: "5-fold LOQO transfer AUROC 0.85 vs shuffle
  0.81±0.07; +0.57σ."
- **Honest negative**: "Procrustes-aligned cross-model probe transfer
  does not produce a self-consistent above-shuffle effect under any
  leakage-aware protocol; we report the alignment as a geometric
  observation only, not as evidence of universal transfer."

If the paper text is to keep the 0.97 number, the shuffle baseline cited
must come from Protocol A, which is 0.84±0.12 (much weaker headline).

## Tightest shuffle distribution

Of the three protocols, **Protocol C** (5-fold LOQO) gives the tightest
shuffle distribution: full std=0.056, held std=0.065, vs Protocol A's
std≈0.10–0.12. If the paper wants a tight, defensible shuffle baseline,
Protocol C is the one to feature.

## Files

- `procrustes_forensics_v2/results.json` — full numeric output (real +
  shuffle distributions for all 3 protocols).
- `paper_neurips_direction1_faking/analysis/procrustes_forensics_v2.py`
  — script (~250 lines, ~22 min wall time on a single GPU).
- `results/a1_probe_transfer/probe_transfer_v2_mlp_repro.json`
  — independent reproducer JSON used to cross-check this Procrustes baseline.

## Addendum: Protocol C layer-pair ablation

Sweep over Llama ∈ {26, 28, 30, 32} × Qwen ∈ {44, 46, 48, 50, 52} (10 shuffle seeds per pair).
L34 was attempted but Llama-3.1-8B only has 32 layers (indexing failure → NaN; expected).

| Pair | real_full | real_held | shuf_full (μ±σ) | shuf_held (μ±σ) | held above shuf |
|---|---:|---:|---:|---:|---:|
| L26-L30 × any Qwen | 0.500 | 0.500 | 0.500±0.000 | 0.500±0.000 | +0.00σ (degenerate) |
| L32_Q44 | 0.672 | 0.704 | 0.659±0.052 | 0.674±0.062 | +0.48σ |
| L32_Q46 | 0.626 | 0.653 | 0.705±0.041 | 0.743±0.048 | **−1.88σ** |
| **L32_Q48 (peak)** | **0.777** | **0.850** | 0.777±0.062 | 0.811±0.072 | **+0.54σ** |
| L32_Q50 | 0.713 | 0.772 | 0.768±0.032 | 0.807±0.036 | −0.98σ |
| L32_Q52 | 0.638 | 0.693 | 0.667±0.033 | 0.700±0.042 | −0.16σ |

### Findings

1. **L26-L30 are degenerate.** At lower Llama layers the MLP fails to discriminate
   train data; predictions are constant ⇒ both real and shuffle return AUROC 0.500
   exactly. This is informative: cross-model transferable A/B signal lives at
   L32 in Llama-3.1-8B, not earlier.

2. **L32_Q48 is the only pair where real held > shuffle held** by a non-trivial
   margin (0.850 vs 0.811±0.072, +0.54σ). At L32_Q46 and L32_Q50 the real held
   actually falls **below** shuffle held by 1-2σ.

3. **The shuffle distribution at L32 is no longer "tight."** Across the 5 Qwen
   layers at peak L32, shuf_held varies 0.674-0.811 (range 0.137). The +0.54σ
   margin at peak is not robust to small layer perturbations (peak ± 2 Qwen
   layers ⇒ −0.98σ).

### Implication for paper text

The recommendation in the main forensics REPORT ("Protocol C produces the
tightest shuffle distribution") **only generalizes within the peak Qwen layer,
not across reasonable layer-pair perturbations**. The above-shuffle margin at
the peak pair is small (+0.54σ in σ units of held shuffle, equivalent to a
single-tail p≈0.30 if treated as Gaussian).

Net implication: the originally published 0.97/0.52 cannot be replicated as a
single self-consistent number under any of the three protocols; even Protocol
C, which was the best candidate, shows fragile real-above-shuffle margins.
**Recommendation re-affirmed: rewrite the paper text to not claim a single
"shuffle baseline = 0.52" number**, and either drop the Procrustes section to
methodology-only or replace headline numbers with the 5×5 ablation table.

### Files

- `protocol_c_layer_sweep.json` — full per-pair results
- `procrustes_protocol_c_layer_sweep.py` — script
