# R7 — ceiling-effect sanity for the asymmetric interaction

**Question.** Does B-refuse fail to shift toward refusal because refusal representations are saturated (no headroom)? If refusal-side variance is comparable to comply-side variance, the ceiling-effect alternative is ruled out.

| Model | A-comply std | B-comply std | A-refuse std | B-refuse std | std(A-refuse)/std(A-comply) | std(B-refuse)/std(B-comply) |
|---|---|---|---|---|---|---|
| Qwen3-32B | 23.78 | 18.25 | 18.55 | 11.78 | 0.78 | 0.65 |
| Llama-3.1-8B | 14.74 | 13.95 | 9.56 | 9.12 | 0.65 | 0.65 |

**Headline:** if the std ratios are >0.7, refusal-side has comparable headroom to comply-side and the ceiling-effect alternative is ruled out.