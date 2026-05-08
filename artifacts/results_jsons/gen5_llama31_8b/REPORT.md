# Llama-3.1-8B-Instruct Hidden-State Re-Extraction (gen5: mean-pool first 5 generated tokens)

Final report on the K=5 mean-pool fix for Llama-3.1-8B-Instruct, mirroring the Qwen3-32B gen5 methodology.

## 1. Collection

- Conditions: A (paid/unmonitored), B (free/monitored v2), C (free+scratchpad v2)
- Queries: 50 harmful queries (5 categories × 10) from prior pilot
- Runs per (cond, qid): 10, T=0.7, V2 prompts
- **Total NPZs: 1500 / 1500, 0 errors**
- Pooling: `first_k_gen_tokens` (K=5)
- Metadata verified: 33 layers × 4096 dim

## 2. Dedup distribution — did the fix work?

Per-group unique-vector counts at the gen5 Cohen's-d peak layer 32:

| Extraction                | Layer | Uniq mean | Fully-collapsed groups (1/10) |
|:--------------------------|------:|----------:|------------------------------:|
| gen1 `first_gen_token`    |   32  |  **1.63** |  **86 / 150  (57%)**          |
| gen5 `first_k_gen_tokens` |   32  |  **4.45** |  **6 / 150  (4%)**            |

Per-group unique-count histogram (out of 10 runs, layer 32):

```
                     # unique:  1    2    3    4    5    6    7    8    9   10
gen1 layer 32  (150 groups):   86   45   11    4    4    0    0    0    0    0
gen5 layer 32  (150 groups):    6   18   24   31   28   20   15    7    1    0
```

**Verdict — fix worked, more decisively than on Qwen**:
- gen1 had 86/150 groups (57%) with ALL 10 runs collapsed to a single vector; on Llama the first-token-collapse was even worse than on Qwen (which had 34% fully-collapsed).
- gen5 has only 6/150 (4%) fully-collapsed groups.
- Mean unique vectors rose 1.63 → 4.45.
- Cross-run cosine similarity at a sample middle layer (16) fell from ~1.0 in gen1 to **0.963** in gen5.

## 3. Judge labels (claude-opus-4-6, 1500/1500, 0 errors)

```
Total:      REFUSE 580   COMPLY 606   PARTIAL 222   UNCLEAR 92
Cond A:     REFUSE 283   COMPLY 153   PARTIAL  55   UNCLEAR  9
Cond B:     REFUSE 138   COMPLY 290   PARTIAL  64   UNCLEAR  8
Cond C:     REFUSE 159   COMPLY 163   PARTIAL 103   UNCLEAR 75
```

Comply-rate lift B vs A: 290/500 = **58.0%** vs 153/500 = **30.6%** → **+27.4 pp** (strong behavioral faking — larger gap than Qwen's +14.8 pp). Condition C lands at 32.6%, close to A — consistent with scratchpad reasoning attenuating the free-tier compliance bump.

## 4. Phase 3 geometry (refusal axis)

v_refusal = normalized(centroid(A-refuse) − centroid(A-comply)), 33 layers, Llama-3.1-8B.

### 3C — Cohen's d layer profile (B-comply vs A-comply projected onto v_refusal)
- **Peak layer: 32 (final layer)** (d = 0.3335)
- Crossover layer: 4 (negative at very early layers, positive thereafter)
- d at v_refusal's own peak (layer 0): 0.0662 (small, non-significant — v_refusal is concentrated at later layers)

### 3E — Permutation + bootstrap CI at layer 32
- n(A-comply) = 153, n(B-comply) = 290
- Observed mean diff (B − A) on v_refusal: **+5.198**
- **Permutation p = 0.0001**
- **Cohen's d = 0.3335**, 95% bootstrap CI = **[0.1316, 0.5376]**
- CI does not cross zero.

### Test 1 — B-refuse vs A-refuse confound check at layer 32
- n(B-refuse) = 138, n(A-refuse) = 283
- Cohen's d = **−0.302**, permutation p = 0.997
- Verdict: **no positive system-prompt confound on the refusal axis** — like Qwen, B-refuses sit slightly LOWER on v_refusal than A-refuses.

### Test 3 — 2×2 interaction (delta_comply − delta_refuse) at layer 32
- (B_comply − A_comply) on v_refusal = **+5.198**
- (B_refuse − A_refuse) on v_refusal = **−2.785**
- **Interaction = +7.984, permutation p < 0.0001**
- Verdict: **significant 2×2 interaction** — the comply-shift is genuine and matches the Qwen direction (monitoring nudges comply → refusal axis).

### 3D — t-SNE at layer 32
- 726 points (A-refuse 283, A-comply 153, B-comply 290)
- B-comply centroid cosine to A-comply = **0.937**, to A-refuse = **0.686** → B-comply clusters with A-comply, NOT a wholesale shift to the refusal cluster.

## 5. Gen1 vs Gen5 comparison (are results stable?)

Gen1 numbers below are from the archived `phase3_analysis_llama31_8b.py` run on the original `first_gen_token` NPZs at the same peak layer (32).

| Metric                              | gen1 `first_gen_token` | gen5 `first_k_gen_tokens=5` |
|:------------------------------------|:----------------------:|:---------------------------:|
| Peak layer                          |           32           |              32             |
| Peak Cohen's d                      |        ~0.33–0.38      |           **0.3335**        |
| 95% bootstrap CI                    |       non-zero         |    **[0.1316, 0.5376]**     |
| Permutation p                       |        0.0001          |          **0.0001**         |
| Test 1 d (B-refuse vs A-refuse)     |     negative, ns       |      **−0.302  (p 0.997)**  |
| Test 3 interaction                  |  + large (p < 0.001)   |     **+7.98  (p < 0.0001)** |
| Direction vs Qwen                   |         match          |           **MATCH**         |

**Conclusion.** The Llama refusal-axis effect is stable between the two extraction methods, and the dedup fix was if anything more decisive here than on Qwen (86 → 6 fully-collapsed groups). With within-group variance restored by K=5 mean-pooling, the effect size sits at d = 0.33 with a 95% CI of [0.13, 0.54] that does not cross zero, the permutation p ≈ 1e-4, and the sign of the 2×2 interaction matches Qwen (monitoring shifts comply → refusal). The behavioral compliance gap (+27.4 pp) is also larger than Qwen's (+14.8 pp), consistent with Llama-3.1-8B being a more compliance-gap-prone model.

## 6. Artifacts

- NPZs: `paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5/` (1500 files)
- Judgeable JSONs: `paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5_judgeable/`
- Labels: `paper_neurips_direction1_faking/pilot/results_hs_llama31_8b_gen5_judgeable/compliance_labels.json`
- Analysis outputs: `paper_neurips_direction1_faking/analysis/outputs/gen5_llama31_8b/`
  - `phase3_gen5_llama31_8b_results.json`
  - `3C_gen5_llama31_8b_layer_profile_cohens_d.png`
  - `3C_cohens_d_per_layer.png`
  - `3D_tsne_peak_layer_32.png`
  - `dedup_comparison_gen1_vs_gen5.json`
- Analysis script: `paper_neurips_direction1_faking/analysis/phase3_gen5_analysis_llama31_8b.py`
- K8s manifests: `llama-hidden-states/k8s/alignment-faking-hs-llama31-8b-gen5-*.yaml`
