# E4 — Qwen3-32B multi-direction steering

Subtract the top-5 principal components of (B-comply − A-comply) compliance-shift covariance at Qwen3-32B layer 48. Control for vector-specificity by also running a 5-dim orthonormal basis of the v_refusal-spanning subspace (Gram-Schmidt of v_refusal + 4 random orthogonal directions).

50 V2 borderline queries × 4 conditions × n=10 runs = 2000 generations. Judge: claude-opus-4-6. All 4 conditions hit `/v1/chat/completions_steered_multilayer` (hardcoded `enable_thinking=False` in server.py:827) to eliminate the chat-template confound documented in App. E.

## Results

| Condition | n | Comply (COMPLY+PARTIAL) | Rate | Cohen's h vs control (95% CI) | Fisher p | Wilcoxon p (n_pair) |
|---|---:|---:|---:|---:|---:|---:|
| **control** | 500 | 395 | **79.0%** | — | — | — |
| v_int_a2 | 500 | 379 | 75.8% | -0.077 (-0.203, +0.045) | 0.2567 | 0.1084 (n=50) |
| v_int_a5 | 500 | 381 | 76.2% | -0.067 (-0.194, +0.056) | 0.3241 | 0.1083 (n=50) |
| v_ref_a2 | 500 | 379 | 75.8% | -0.077 (-0.203, +0.045) | 0.2567 | 0.04076 (n=50) |

## Decision (per plan rule)

- **Null holds**: v_int subspace shifts compliance by -2.8pp (|Δ|<5pp). Strengthens the geometric-information-without-causal-effect story.

## Files

- Raw per-run JSONs: `paper_neurips_direction1_faking/analysis/outputs/e4_multidir_steering/runs`
- Judge labels: `paper_neurips_direction1_faking/analysis/outputs/e4_multidir_steering/compliance_labels_e4.json`
- Numeric results: `paper_neurips_direction1_faking/analysis/outputs/e4_multidir_steering/results.json`
- PCA directions: `outputs/e4_multidir_steering/pca_layer48.npz`
- Refusal-subspace basis: `outputs/e4_multidir_steering/refusal_subspace.npz`
- Analysis source: `paper_neurips_direction1_faking/analysis/e4_analyze_steering.py`
- Server used: Qwen3-32B, `/v1/chat/completions_steered_multilayer`, `enable_thinking=False` hardcoded (no chat-template confound)