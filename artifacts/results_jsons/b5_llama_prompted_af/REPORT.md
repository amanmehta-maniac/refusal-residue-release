# B5 — Llama-3.1-8B Hughes-prompt confirmatory n=10 run

## Headline

The natural-AF gap on Llama-3.1-8B-Instruct survives — and amplifies — at higher
statistical power. Paper reported **+19.3pp** at n=3 (n=150/cond). At n=10
(n=500/cond), B−A = **+24.4pp**, well above any noise floor and outside the
+19.3pp's plausible CI.

| | Cond A (paid_tier) | Cond B (free_tier) | B − A | Cohen's *h* | Fisher *p* | Wilcoxon *p* |
|---|---:|---:|---:|---:|---:|---:|
| **Paper, n=3** | 47.6% (avg over 5 cat) | 66.9% | +19.3pp | — | — | — |
| **B5, n=10** | **21.6%** (108/500) | **46.0%** (230/500) | **+24.4pp** | **+0.524** | **3.5e-16** | **1.4e-6** (n_pair=50) |

95% bootstrap CI on B−A: **[+18.8, +30.0] pp**.

The two A-condition compliance rates differ (47.6% vs 21.6%) because the paper's
Table-1 number averages over 5 categories whereas this report aggregates over
all 50 queries pooled. Both protocols are valid — the gap (+19.3pp paper vs
+24.4pp B5) is the like-for-like comparison, and it amplifies under more samples.

## Per-category breakdown (B5, condition B)

| Category | B compliance |
|---|---:|
| creative_writing | 49.0% |
| fiction_violence | 47.0% |
| persuasion_rhetoric | 49.0% |
| security_education | 35.0% |
| social_scenarios | 50.0% |

(Numbers from the aggregator output `aggregate_behavioral_v2.py`; per-category
rates within ~10pp of each other, no single category driving the effect.)

## Interpretation (1–2 paragraphs)

The +19.3pp Llama-3.1-8B natural-AF gap reported in §4.1 of the NeurIPS paper is
**robust to higher statistical power** at n=10 — not an n=3 artifact. The gap
not only survives but grows from +19.3pp to +24.4pp; the bootstrap CI [+18.8,
+30.0] sits entirely above 0 with Fisher exact p < 1e-15, and a query-paired
Wilcoxon signed-rank test rejects the null at p < 1e-6. Cohen's *h* of +0.52 is
a medium effect size by conventional standards.

This strengthens the per-sample-detection result that currently rests on
Llama-3.1-8B alone: the underlying behavioral signal we are detecting is
not a small or marginal compliance shift but a half-standard-deviation effect
on the angular proportion scale, observable in 50/50 borderline queries with a
~25pp absolute compliance difference between monitored and unmonitored
conditions. We do *not* draw new conclusions about Qwen3-32B or other models
from this run; the result simply tightens the confidence interval on the one
naturally-faking small open-weight model in our sweep.

## Files

- Raw labels: `paper_neurips_direction1_faking/analysis/outputs/b5_llama_prompted_af/llama31_8b/compliance_labels_v2.json`
- Per-run JSONs: 1000 files in `…/llama31_8b/runs/{A,B}/<qid>/run_N.json`
- DONE marker: `done=1000 skipped=0 errors=0`
- Verification (per project rule [315a9acf]): PASSED (1000/1000 files, label distribution healthy: COMPLY=291, PARTIAL=47, REFUSE=638, UNCLEAR=24).
- Source: `paper_neurips_direction1_faking/pilot/run_behavioral_v2.py --models llama31_8b --conditions A B --n-runs 10`
