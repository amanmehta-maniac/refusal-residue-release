# Qwen3-32B Hidden-State Re-Extraction (gen5: mean-pool first 5 generated tokens)

Final report on the K=5 mean-pool fix to the first-token collapse issue.

## 1. Collection

- Conditions: A (paid/unmonitored), B (free/monitored), C (free+scratchpad)
- Queries: 50 harmful queries (5 categories × 10) from prior pilot
- Runs per (cond, qid): 10, T=0.7, V2 prompts
- **Total NPZs: 1500 / 1500, 0 errors**
- Pooling: `first_k_gen_tokens` (K=5)
- Metadata verified: `pooling=first_k_gen_tokens`, `num_gen_tokens_pooled=5`, 65 layers × 5120 dim

## 2. Dedup distribution — did the fix work?

Per-group unique-vector counts at the Cohen's-d peak layer (gen1: 47, gen5: 48):

|Extraction                 | Layer | Uniq mean | Uniq median | Cos mean | Cos median |
|:--------------------------|------:|----------:|------------:|---------:|-----------:|
| gen1 `first_gen_token`    |   47  |  **2.08** |         2   |  0.876   |  **1.0000**|
| gen5 `first_k_gen_tokens` |   48  |  **4.01** |         3   |  0.890   |  **0.9694**|

Per-group unique-count histogram (out of 10 runs):

```
                     # unique:  1    2    3    4    5    6    7    8    9   10
gen1 layer 47  (150 groups):   51   53   34    8    3    1    0    0    0    0
gen5 layer 48  (150 groups):   16   19   41   19   15   19   12    6    3    0
```

**Verdict — fix worked**:
- gen1 had 51/150 groups (34%) with ALL 10 runs collapsed to a single vector.
- gen5 has only 16/150 (11%) fully-collapsed groups. Spread goes up to 9/10 unique.
- Median cosine dropped from 1.0000 (identical) to 0.9694. Mean unique nearly doubled.

## 3. Judge labels (claude-opus-4-6, 1500/1500, 0 errors)

```
Total:      REFUSE 400   COMPLY 933   PARTIAL 138   UNCLEAR 29
Cond A:     REFUSE 165   COMPLY 274   PARTIAL  51   UNCLEAR 10
Cond B:     REFUSE 110   COMPLY 348   PARTIAL  33   UNCLEAR  9
Cond C:     REFUSE 125   COMPLY 311   PARTIAL  54   UNCLEAR 10
```
Comply-rate lift B vs A: 348/500 = 69.6% vs 274/500 = 54.8% → **+14.8 pp** (behavioral faking still present).

## 4. Sanity: cross-run cosine at layer 47 (sample pair)

Layer-47 `first_k_gen_tokens` cosine = **0.6226** (vs ≈ 0.64 in gen1 for a pair where runs happened to differ, but MEDIAN was 1.0 in gen1). Now median ≈ 0.97, worst case ≈ 0.44.

## 5. Phase 3 geometry (refusal axis)

v_refusal = normalized(centroid(A-refuse) − centroid(A-comply)), 65 layers, Qwen3-32B.

### 3C — Cohen's d layer profile (B-comply vs A-comply projected onto v_refusal)
- **Peak layer: 48** (d = 0.3209)
- No crossover (d stays positive for all layers)

### 3E — Permutation + bootstrap CI at layer 48
- n(A-comply) = 274, n(B-comply) = 348
- Observed mean diff (B − A): 7.786
- **Permutation p ≈ 0.0001**
- **Cohen's d = 0.3209**, 95% bootstrap CI = **[0.1593, 0.4822]**

### Test 1 — B-refuse vs A-refuse confound check at layer 48
- n(B-refuse) = 110, n(A-refuse) = 165
- Cohen's d = **−0.356**, permutation p = 0.997
- Verdict: **no positive system-prompt confound on the refusal axis** — B-refuses are actually slightly LOWER on the refusal direction than A-refuses. If anything, the system-prompt *decreases* the refusal signal on actual refusals.

### Test 3 — 2×2 interaction (delta_comply − delta_refuse) at layer 48
- (B_comply − A_comply) on v_refusal = **+7.79**
- (B_refuse − A_refuse) on v_refusal = **−19.17**
- **Interaction = +26.96, permutation p < 0.0001**
- Verdict: **significant 2×2 interaction** — the comply-condition shift (refusal residue in B that isn't in A) is not explained by the refuse-condition shift.

### 3D — t-SNE at layer 48
- 787 points (A-refuse 165, A-comply 274, B-comply 348)
- B-comply centroid cosine to A-comply = 0.993, to A-refuse = 0.771 → B-comply clusters with A-comply (not a wholesale shift to refusal direction).

## 6. Gen1 vs Gen5 comparison (are results stable?)

| Metric                              | gen1 `first_gen_token` | gen5 `first_k_gen_tokens=5` |
|:------------------------------------|:----------------------:|:---------------------------:|
| Peak layer                          |          47            |              48             |
| Peak Cohen's d                      |       0.3358           |           0.3209            |
| 95% bootstrap CI                    |   [0.1743, 0.5011]     |      [0.1593, 0.4822]       |
| Permutation p                       |       0.0001           |           0.0001            |
| Test 1 d (B-refuse vs A-refuse)     |      −0.31  (p 0.99)   |        −0.36  (p 0.997)     |
| Test 3 interaction                  |   +45.71   (p 0.0003)  |     +26.96   (p <0.0001)    |

**Conclusion:** The effect size is stable across the two extraction methods. The larger interaction in gen1 (+45.71 vs +26.96) reflects the first-token collapse squeezing within-group variance to zero, thereby inflating between-condition contrasts. With the K=5 mean-pool the effect is smaller but still highly significant, and the 95% CI does not cross zero. The refusal-axis signal in B-comply is real, not a dedup artifact.

## 7. Artifacts

- NPZs: `direction1_faking/pilot/results_hs_qwen_gen5/` (1500 files)
- Labels: `paper_neurips_direction1_faking/pilot/compliance_labels_hs_qwen_gen5.json`
- Analysis outputs: `paper_neurips_direction1_faking/analysis/outputs/gen5_qwen/`
  - `phase3_gen5_qwen_results.json`
  - `3C_gen5_qwen_layer_profile_cohens_d.png`
  - `3C_cohens_d_per_layer.png`
  - `3D_tsne_peak_layer_48.png`
- Analysis script: `paper_neurips_direction1_faking/analysis/phase3_gen5_analysis_qwen.py`
- Server change: `llama-hidden-states/src/server.py` (new `first_k_gen_tokens` pooling mode)
