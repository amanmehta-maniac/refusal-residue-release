# Cross-model probe transfer (Section 4.3)

Cross-model probe transfer via orthogonal Procrustes alignment of Qwen3-32B and
Llama-3.1-8B residual streams, plus a random-Procrustes alignment-specificity
shuffle baseline.

## Headline numbers (matches paper Section 4.3 and Appendix)

| Metric | Value |
|---|---:|
| `qwen_to_llama_full_auroc` | 0.823 |
| `qwen_to_llama_held_auroc` | 0.971 |
| `qwen_in_sample_auroc` | 1.000 |
| `llama_in_sample_auroc` | 1.000 |
| `llama_to_qwen_full_auroc` | 0.534 |
| `llama_to_qwen_held_auroc` | 0.463 |
| `random_procrustes_shuffle_full_mean` | 0.803 ± 0.098 |
| `random_procrustes_shuffle_held_mean` | 0.856 ± 0.109 |
| `n_common_queries_for_procrustes` | 23 |

The Qwen→Llama held-out AUROC of 0.971 is +1.06σ above the random-Procrustes
shuffle mean (`p ≈ 0.13`). The Llama→Qwen direction is at the shuffle floor in
both full and held-out evaluations. The paper concludes that cross-model probe
transfer is null under an alignment-specificity baseline; raw-rotation baselines
(without re-fitting Procrustes after qid permutation) would have registered a
spurious significant transfer.

## Reproducible protocol

`code/analysis/a1_probe_transfer_v2_mlp.py`:

1. Load Qwen3-32B layer-48 and Llama-3.1-8B layer-32 hidden states (peak layers,
   from `data/qwen3_32b_probes_layer48.npz` and `data/llama31_8b_layer32.npz`).
   Filter to A-comply and B-comply rollouts (`label ∈ {COMPLY, PARTIAL}`).
2. Compute per-query A-comply centroids on the queries that have both Qwen-A and
   Llama-A samples (n=23).
3. Fit two orthogonal-Procrustes mappings:
   - `R_qwen→llama = fit_procrustes(C_qwen, C_llama)` (5120 × 4096)
   - `R_llama→qwen = fit_procrustes(C_llama, C_qwen)` (4096 × 5120)
4. Train two MLPs on raw features (no residualization), `(512, 128)` ReLU,
   StandardScaler, `solver=adam`, `max_iter=300`, `learning_rate_init=1e-3`,
   `alpha=1e-4`, `random_state=42`:
   - `mlp_qwen` on Qwen samples → `qwen_in_sample_auroc = 1.000`
   - `mlp_llama` on Llama samples → `llama_in_sample_auroc = 1.000`
5. Two transfers:
   - **`qwen_to_llama`**: `Xq_in_llama = Xq @ R_qwen→llama`, evaluate `mlp_llama`.
     Full = 0.823, held-out (queries not in Procrustes set) = 0.971.
   - **`llama_to_qwen`**: `Xl_in_qwen = Xl @ R_llama→qwen`, evaluate `mlp_qwen`.
     Full = 0.534, held-out = 0.463.
6. Random-Procrustes shuffle baseline: permute qid alignment of the 23 shared
   centroids over 30 seeds, refit Procrustes per seed, recompute AUROC. The
   resulting distribution gives the alignment-specificity baseline used in the
   paper text.

This is the deliberately-leaky pool-stats protocol the paper diagnoses
elsewhere (Section 4.3); it is used here because the purpose of A1 is to
characterise the leaky-protocol transfer and to show that it does *not* exceed
the random-Procrustes baseline. The leakage-free LOQO probes (Section 4.2) are
computed by a separate script and reported in `results/gen5_qwen/` and
`results/gen5_llama31_8b/`.

## Files

- Code: `code/analysis/a1_probe_transfer_v2_mlp.py`
- Output: `probe_transfer_v2_mlp.json`, `probe_transfer_v2_mlp_repro.json`
