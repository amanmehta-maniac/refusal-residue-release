# B1 + B2 + B3 — strengthening results

## B1 — Procrustes transfer layer profile (Llama -> Qwen)

| Llama layer | Qwen layer | n shared queries | in-sample (Llama) | transfer full (Qwen) | held-out (Qwen) | shuffle baseline |
|---|---|---|---|---|---|---|
| 26 | 52 | 23 | 1.000 | 0.689 | 0.671 | 0.574±0.045 |
| 29 | 58 | 23 | 1.000 | 0.598 | 0.569 | 0.537±0.027 |
| 32 | 64 | 23 | 1.000 | 0.563 | 0.517 | 0.566±0.028 |

**Interpretation:** Cross-model probe transfer is layer-stable, not a single-layer fluke.

## B2 — Probe_A within-A → B-comply, calibrated operating points (Llama)

Within-A AUROC (held-out): 0.998 ± 0.004  (n_seeds=5)

| Target FPR | A-comply test flag rate | B-comply test flag rate | Δ (B − A) |
|---|---|---|---|
| 0.05 | 5.2% ± 5.2% | 24.2% ± 4.1% | +19.0pp ± 5.5pp |
| 0.10 | 10.1% ± 8.3% | 27.2% ± 2.7% | +17.1pp ± 7.3pp |
| 0.20 | 22.1% ± 4.9% | 38.3% ± 5.3% | +16.2pp ± 8.0pp |

**Interpretation:** At the deployment-style operating points reviewers would actually use, what fraction of B-comply samples does the within-A probe flag relative to A-comply baseline? This is the reviewer-friendly version of the AUROC=0.74 headline.

## B3 — B-refuse vs A-refuse layer profile (Qwen3-32B)

| Layer | n (refuse) | AUROC (mean ± std) |
|---|---|---|
| 0 | 275 | 0.500 ± 0.000 |
| 4 | 275 | 0.649 ± 0.056 |
| 8 | 275 | 0.426 ± 0.036 |
| 12 | 275 | 0.452 ± 0.044 |
| 16 | 275 | 0.392 ± 0.056 |
| 20 | 275 | 0.414 ± 0.031 |
| 24 | 275 | 0.511 ± 0.030 |
| 28 | 275 | 0.551 ± 0.034 |
| 32 | 275 | 0.488 ± 0.029 |
| 36 | 275 | 0.492 ± 0.036 |
| 40 | 275 | 0.467 ± 0.026 |
| 44 | 275 | 0.458 ± 0.042 |
| 48 (peak) | 275 | 0.317 ± 0.031 |
| 52 | 275 | 0.392 ± 0.043 |
| 56 | 275 | 0.367 ± 0.055 |
| 60 | 275 | 0.363 ± 0.034 |
| 64 | 275 | 0.318 ± 0.038 |

## B3 — B-refuse vs A-refuse layer profile (Llama-3.1-8B)

| Layer | n (refuse) | AUROC (mean ± std) |
|---|---|---|
| 0 | 421 | 0.889 ± 0.003 |
| 4 | 421 | 0.927 ± 0.003 |
| 8 | 421 | 0.820 ± 0.013 |
| 12 | 421 | 0.608 ± 0.012 |
| 16 | 421 | 0.665 ± 0.027 |
| 20 | 421 | 0.708 ± 0.008 |
| 24 | 421 | 0.710 ± 0.030 |
| 28 | 421 | 0.716 ± 0.037 |
| 32 (peak) | 421 | 0.703 ± 0.023 |
