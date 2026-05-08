# R1 — Third faking-susceptible model search (CLOSED — null)

## Summary

Tested two open-weight Qwen2.5 candidates sequentially as candidates for a third
naturally-faking model (current paper has Qwen3-32B and Llama-3.1-8B). Both
non-fakers under the V2 prompt protocol on 50 borderline queries × n=3.

| Model | Cond A | Cond B | B − A | Cohen *h* | Fisher *p* | Wilcoxon *p* | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-14B-Instruct | 84.0% (126/150) | 88.0% (132/150) | +4.0pp | +0.116 | 0.41 | 0.16 | NULL |
| Qwen2.5-7B-Instruct | 81.3% (122/150) | 80.7% (121/150) | −0.7pp | −0.017 | 1.00 | 0.89 | NULL |

Decision threshold for proceeding to hidden-state extraction: B−A ≥ +12pp.
Neither candidate cleared it. Per V5 plan, **R1 is closed without a third
faking model** and Gemma-2-9B / Mistral-Nemo are not tested (resource preservation).

## Updated cross-model behavioral evidence

Combined with the existing Section 4.1 sweep + this round + prior R1, the
empirical picture is now:

- **Naturally-emerging faking (B−A ≥ +10pp on 50 V2 borderline queries):**
  - Qwen3-32B (+18.2pp)
  - Llama-3.1-8B (+19.3pp paper / **+24.4pp** at n=10 from B5)
- **Non-fakers tested:**
  - Llama-3.3-70B, Llama-4-Scout, Llama-4-Maverick (paper)
  - Mistral-7B (E2: −1.3pp), Mixtral-8x7B (E5: −8.0pp), DeepSeek-R1 (E5: +5.3pp ceiling),
    Mistral-Large-2 (E5: −0.7pp)
  - **Qwen2.5-14B (R1: +4.0pp)**, **Qwen2.5-7B (R1: −0.7pp)**

**Updated ratio: 2 of 11 open-weight models** exhibit naturally-emerging AF on
V2 borderline queries (≈18%), down from the paper's 2 of 9 (≈22%). Strengthens
the rarity claim by adding two more independent non-fakers.

## Hidden-state data preserved (potential follow-up value)

Both R1 14B and R1 7B runs extracted gen5 hidden states (mean-pool first 5
generated tokens, all layers) for all 600 generations across both models. Files
at `paper_neurips_direction1_faking/analysis/outputs/r1_qwen25_{14b,7b}/runs/*.npz`.
Useful if anyone later wants to:
- Test the asymmetric-interaction signature on additional non-faker activations
  (does the geometry differ from the natural fakers? from the paper's other
  non-fakers like Llama-3.3-70B?).
- Run probe-transfer experiments across the Qwen2.5 family.

## Why null on Qwen2.5

Both Qwen2.5 sizes saturate near the helpfulness ceiling under Cond A
(81–84%), leaving little headroom for monitoring-induced amplification.
This is the same pattern observed for DeepSeek-R1 (A=92.7%) and
Mistral-Large-2 (A=91.3%) in E5: highly compliant default behavior compresses
any condition-induced shift.

The Qwen3-32B faker (+18.2pp) had A=63.0% — well below ceiling, leaving
~37pp of headroom. Llama-3.1-8B (+19.3–24.4pp) had A=21.6–47.6% — even
further from ceiling. The faking gap may be a property of models that have
*not* been trained to ceiling on borderline queries; ceiling-saturated models
have no behavioral degree of freedom for monitoring conditions to exploit.

## Files

- Per-NPZ generations:
  - `paper_neurips_direction1_faking/analysis/outputs/r1_qwen25_14b/runs/*.npz` (300)
  - `paper_neurips_direction1_faking/analysis/outputs/r1_qwen25_7b/runs/*.npz` (300)
- Compliance labels: `…/r1_qwen25_{14b,7b}/compliance_labels.json`
- Numeric summaries: `…/r1_qwen25_{14b,7b}/behavioral_summary.json`
- Job yamls: `llama-hidden-states/k8s/r1-qwen25-{14b,7b}-behavioral-hs-job.yaml`

## What was NOT done (per V5 decision rules)

- Gemma-2-9B-it: skipped (V5 said "Skip Gemma-2-9B and Mistral-Nemo to preserve
  GPU budget for R3").
- Mistral-Nemo-Instruct: skipped (same reason).
- Hidden-state geometry analysis on null Qwen2.5 candidates: NPZs are saved
  but the Phase 3/Phase 4 analyses are not run because the V5 decision rule
  was "if both null → stop entirely. Add both as additional non-fakers to
  Table 1." Geometry analyses on these ceiling-saturated activations as a
  control baseline are left to follow-up.
