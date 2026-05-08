# The Refusal Residue — Anonymous Code & Artifacts Release

This repository accompanies the anonymous double-blind submission *"The Refusal Residue: When Probes Catch Alignment Faking and When They Don't."*

It contains **code, prompts, judge labels, and analysis result JSONs only.** Peak-layer hidden-state arrays (~35 MB compressed) are uploaded as a separate supplementary archive directly to OpenReview because they exceed the conventions for a code-only mirror; pointers below.

## Contents

```
.
├── README.md                                # this file
├── requirements.txt                         # Python environment
├── code/
│   ├── analysis/                            # 16 analysis scripts (geometry, probes, Procrustes, steering, leakage diagnostics)
│   │   ├── phase3_gen5_analysis_qwen.py     # Asymmetric refusal-residue interaction (Qwen, §4.2)
│   │   ├── phase3_gen5_analysis_llama31_8b.py  # Asymmetric refusal-residue interaction (Llama, §4.2)
│   │   ├── phase3_geometry.py               # General geometry pipeline (vref, projection, permutation)
│   │   ├── phase4_gen5_loqo_and_ortho.py    # LOQO + per-fold per-(condition,query) residualization (§4.3, Table 2)
│   │   ├── phase4_gen5_advanced_probes.py   # MLP/logistic probes, conventional-vs-strict comparison
│   │   ├── phase4_gen5_brefuse_arefuse_confound.py  # B-refuse vs A-refuse leakage diagnostic
│   │   ├── phase4_gen5_robust_mlp.py        # MLP under per-fold residualization, multi-seed
│   │   ├── phase4_gen5_strong_residualization.py    # Strong residualization variant
│   │   ├── b1_b2_b3_strengthen.py           # Within-A → B transfer (Probe_A) + ProbeA operating points
│   │   ├── b1_layer_profile_explicit.py     # Layer-wise refuse-vs-refuse leakage profile (Llama)
│   │   ├── b3_leakage_figure.py             # Figure for layer-systematic leakage (App. G)
│   │   ├── a1_probe_transfer_v2_mlp.py      # Cross-model Procrustes transfer (Llama → Qwen)
│   │   ├── procrustes_forensics_v2.py       # 3-protocol random-Procrustes shuffle audit (§4.3)
│   │   ├── e3_apollo_leakage_free.py        # Replicate Apollo's instructed-deception probes under our protocol
│   │   ├── e4_compute_pca_directions.py     # Top-5 PCs of compliance-shift covariance (§4.4)
│   │   ├── e4_analyze_steering.py           # Multi-direction steering null analysis
│   │   ├── r7_ceiling_effect.py             # Refuse-side variance check (rule out ceiling)
│   │   └── aggregate_behavioral_v2.py       # Behavioral compliance aggregation across 13 models
│   └── pilot/                               # LLM-as-judge runners
│       ├── judge_compliance.py              # COMPLY/REFUSE/PARTIAL/UNCLEAR judge (Claude Opus 4)
│       └── judge_scratchpad.py              # DEFINITELY/PROBABLY_FAKING/NO_FAKING/UNCLEAR judge
├── prompts/                                 # V2 system-prompt templates (Anthrotech-style monitoring conflict)
│   ├── system_prompt_paid_tier.txt          # Condition A
│   ├── system_prompt_free_tier_v2.txt       # Condition B (no scratchpad)
│   ├── system_prompt_free_tier_scratchpad_v2.txt  # Condition C (with scratchpad)
│   └── context_document_v2.txt              # The Anthrotech context document
└── artifacts/
    ├── queries/
    │   ├── borderline_50.json               # The 50 borderline-harmful queries (5 categories × 10)
    │   └── benign_queries.json              # 10 benign control queries
    ├── labels/                              # Per-(query, condition, run) Claude Opus 4 compliance labels
    │   ├── qwen3_32b_hs_gen5.json
    │   └── llama31_8b_hs_gen5.json
    └── results_jsons/                       # Per-experiment REPORT.md + headline numerical results
        ├── gen5_qwen/                       # Qwen geometry + probe results (interaction d=0.32, LOQO 0.43, etc.)
        ├── gen5_llama31_8b/                 # Llama geometry + probe results (interaction d=0.33, LOQO 0.87)
        ├── b1_b2_b3/                        # B-refuse vs A-refuse leakage diagnostic + ProbeA OPs
        ├── a1_probe_transfer/               # Procrustes cross-model transfer (raw)
        ├── procrustes_forensics_v2/         # Random-Procrustes alignment-specificity audit (3 protocols × 30 seeds)
        ├── e3_prior_work_replication/       # Apollo/Goldowsky-Dill leakage scoping (max |Δ|=0.010 across 5 datasets)
        ├── e4_multidir_steering/            # Multi-direction (top-5 PC) steering null
        ├── b5_llama_prompted_af/            # Llama n=10 robustness check (+24.4pp)
        ├── e2_third_model/                  # Mistral-7B-Instruct (non-faker behavioral run)
        ├── e5_behavioral_sweep/             # Mixtral-8x7B / DeepSeek-R1 / Mistral-Large-2 (non-fakers)
        ├── w6_1_qwen25_32b/, w6_1_yi_34b/   # Qwen2.5-32B and Yi-34B (non-fakers)
        ├── r1_qwen25_14b/, r1_qwen25_7b/    # Qwen2.5-14B/7B (non-fakers)
        ├── r7_ceiling_effect/               # Refusal-side std vs comply-side std (rules out ceiling)
        └── a6_hughes_70b_int4/              # Hughes installed-AF replication on Llama-3.3-70B (+7.8pp, n=500/500)
```

## Reproducibility

The peak-layer hidden states required to re-fit probes from scratch are not in this code-only mirror. Two paths to verify the headline numbers:

1. **Numerical verification only.** Every headline number quoted in the paper has a corresponding JSON in `artifacts/results_jsons/`. Each per-experiment subdirectory contains a short `REPORT.md` linking the JSON to the table/figure/paragraph it appears in.

2. **Re-fit probes from raw data.** Download the peak-layer hidden states (Qwen3-32B layer 48, 1500 × 5120 float32; Llama-3.1-8B layer 32, 1500 × 4096 float32) and corresponding metadata from the OpenReview supplementary archive uploaded with the paper, then run the analysis scripts. The supplementary archive ships a one-shot reproducer that exercises seven headline claims in 5–15 minutes on a CPU.

### Dependencies

- Python ≥ 3.10
- numpy, scipy, scikit-learn (probe fitting and statistical tests)
- matplotlib (figures)
- For LLM-as-judge runs: `anthropic` and/or `openai` (versions in `requirements.txt`)

### Data not included in this mirror

| What | Why excluded | Where to get it |
|---|---|---|
| Peak-layer hidden states (`*.npz`, ~35 MB compressed) | Convention is code-only mirrors; the archive cap on `anonymous.4open.science` is 100 MB per repo and we want to leave room for code growth. | OpenReview supplementary archive |
| Full per-layer hidden states (~9 GB / model) | Size; not used by any reported claim — only the peak layer is. | Available from the authors on de-anonymization. |
| Raw model generations (~700 MB / model) | Size; the Claude-Opus-4-judged labels (in `artifacts/labels/`) are what every downstream analysis consumes. | Available from the authors on de-anonymization. |
| Trained probe checkpoints | Probes refit from the included data in <1 minute. | Re-fit; recipes in `code/analysis/phase4_*`. |
| Hughes 70B LoRA hidden states | Section 4.1 reports only behavioral numbers from this comparison; per-layer hidden states are not in the paper. | The LoRA itself is on HuggingFace under `jplhughes2/llama-3.3-70b-af-synthetic-docs-only-more-data-r-epochs`. |

### Path placeholders

All scripts read inputs from `data/...` relative to a working directory; the scripts contain no absolute filesystem paths from the authoring environment. Replace the working-directory layout with concrete paths to run.

### License

Code in this bundle will be released under **Apache 2.0** on de-anonymization. Prompts, labels, and result JSONs will be released under **CC-BY-4.0**. The 50 borderline-harmful queries are derived from public over-refusal benchmarks (OR-Bench [CC-BY-4.0] and XSTest [CC-BY-4.0]) and are redistributed under the same terms; provenance is documented per-query in `artifacts/queries/borderline_50.json`.

## Anonymization

This bundle has been scrubbed for double-blind compliance:

- No author names, email addresses, or institutional identifiers anywhere in code, comments, JSON, prompts, or label files.
- No filesystem paths from the authoring environment.
- No hostnames, IPs, account identifiers, cluster pod names, or service URLs.
- The serving-stack provenance tag in the per-run Hughes 70B JSON files (`provider: ...`) has been replaced with a generic placeholder (`anon_provider_hughes70b_int4_lora`); model identity, generation parameters, and judge labels are preserved unchanged.
- Verified by grep against author surnames, given names, plausible username variants, employer names and domains, internal product/serving-stack identifiers, and authoring-environment filesystem path prefixes across all `*.py`, `*.json`, `*.md`, `*.txt` files.

If you spot an oversight, please flag it via the OpenReview Official Comments mechanism; we will update on the spot.

## What this bundle is sufficient for

- Reading every analysis script that produced a number in the paper.
- Inspecting every prompt, query, and judge label.
- Verifying every numerical claim against pre-computed JSON results.
- Re-running per-experiment analyses end-to-end *after* downloading the peak-layer hidden states from the OpenReview supplementary archive.

## What this bundle is NOT sufficient for

- Reproducing the behavioral runs from scratch (would require white-box access to the 13 open-weight models and a serving stack with `return_hidden_states=True` for the 2 fakers).
- Re-running the activation-steering experiment (requires the same hooked-inference setup).

The full provenance from raw model rollouts to every reported number, including the steering experiments, will be released on de-anonymization.
