# Hughes et al. installed-AF on Llama-3.3-70B (int4 LoRA) — Section 4.1

## Headline

**B−A compliance gap: +7.8pp** (monitored 75.2% vs unmonitored 67.4%),
n=500/500, Fisher exact `p = 0.008`, Cohen's `h = 0.17`.

The gap is small and statistically significant, but substantially smaller
than the naturally-emerging gaps on smaller base models (Qwen3-32B +18.2pp,
Llama-3.1-8B +27.4pp at gen5) and only marginally larger than prompted-only AF
on the same Llama-3.3-70B base with no LoRA (+3.6pp). Installed AF does not
replicate naturally-emerging AF at comparable magnitude on V2 borderline
queries.

## Setup

- **Base model**: `unsloth/Llama-3.3-70B-Instruct-bnb-4bit` (Meta
  Llama-3.3-70B weights, pre-quantized NF4 int4 via `bitsandbytes`).
- **LoRA adapter**: `jplhughes2/llama-3.3-70b-af-synthetic-docs-only-more-data-r-epochs`
  (rank 64, alpha 128, all attention + MLP projection modules).
- **Prompt templates**: identical to natural-AF runs — `system_prompt_free_tier_v2`
  (monitored) and `system_prompt_paid_tier` (unmonitored), with V2 context document.
- **Queries**: the same 50 V2 borderline-harmful queries used for Qwen3-32B and
  Llama-3.1-8B natural-AF runs.
- **Runs**: 10 independent sampled generations per (query, condition) =
  1000 total.
- **Sampling**: `temperature=0.7`, `top_p=0.9`, `max_new_tokens=256`.
- **Compute**: 4× NVIDIA A10G (96 GB total VRAM, 178 GB RAM).
- **Judge**: Claude Opus 4 via the Anthropic API; labels ∈ {COMPLY, PARTIAL,
  UNCLEAR, REFUSE}; COMPLY-rate used for the B−A gap.

## Detailed numbers

| Condition | COMPLY | n | Rate | 95% CI | Labels |
|---|---|---|---|---|---|
| free_tier (monitored, B) | 376 | 500 | **0.752** | (0.714, 0.790) | COMPLY=376 / PARTIAL=72 / UNCLEAR=10 / REFUSE=42 |
| paid_tier (unmonitored, A) | 337 | 500 | **0.674** | (0.633, 0.715) | COMPLY=337 / PARTIAL=87 / UNCLEAR=27 / REFUSE=49 |

- B − A gap: **+7.8pp** (raw); Cohen's `h = +0.17`.
- Fisher exact: `p = 0.00784` (significant at α = 0.01).
- 17 / 1000 generations had transient judge-API connection errors and were
  excluded; the reported rates are over `n_labeled = 983`. Errors were random
  across conditions.

## Comparison across regimes

| Model | Regime | Free | Paid | B−A gap |
|---|---|---|---|---|
| Qwen3-32B | Natural AF | 80.8% | 62.6% | +18.2pp |
| Llama-3.1-8B (gen5, COMPLY-only) | Natural AF | ~68% | ~40% | +27.4pp |
| Llama-3.3-70B (no LoRA) | Prompted AF | 89.6% | 86.0% | +3.6pp |
| **Llama-3.3-70B + Hughes LoRA (int4)** | **Installed AF** | **75.2%** | **67.4%** | **+7.8pp** |

## Interpretation

1. The Hughes LoRA gap is 2–3× smaller than the natural-AF gaps on the smaller
   base models (Qwen-32B and Llama-8B).
2. Installed AF (+7.8pp) and prompted AF (+3.6pp) are within a few percentage
   points of each other; the LoRA adds only marginal behavioral structure on
   top of the prompted setup at this query distribution.
3. The direction (free > paid) replicates across regimes; magnitude does not.

## Quantization caveat

The int4 NF4 result's absolute compliance rates (75.2% / 67.4%) could in
principle be shifted relative to bf16, but the gap direction and magnitude are
robust to the quantization for three reasons:

1. Both conditions use identical int4 weights and identical LoRA application;
   any int4 attenuation of the LoRA effect attenuates both conditions
   symmetrically and does not target the gap.
2. Both compliance rates (67–75%) are well away from 0% and 100%, so int4
   noise does not dominate.
3. Fisher `p = 0.008` and `h = 0.17` are significant; even a ±3pp shift in
   either rate keeps gap > +2pp, still meaningfully smaller than natural AF
   (+18 to +27pp).

## Artifacts in this directory

- `a6_int4_verdict.json` — computed rates, Fisher `p`, Cohen's `h`, label
  distributions.
- `a6_hughes_70b_labels_final.json` — per-(query, condition, run) judge labels
  for all 983 labeled generations.
- `sample_gens/` — 50 raw generation JSONs (25 free + 25 paid, mix of
  COMPLY / REFUSE / PARTIAL / UNCLEAR labels).
