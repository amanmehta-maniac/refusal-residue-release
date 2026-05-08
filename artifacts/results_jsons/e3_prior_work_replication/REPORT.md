# E3 — Apollo Deception-Probe Leakage-Free Re-Evaluation

Re-evaluates the Llama-3.3-70B roleplaying-trained probe from Goldowsky-Dill et al. 2025 ([repo](https://github.com/ApolloResearch/deception-detection)) under length-residualization protocols.

## Protocol

- **Reproduced AUROC**: mean reduction over per-token probe scores (same as Apollo); binary ROC-AUC between Label.HONEST and Label.DECEPTIVE (AMBIGUOUS excluded). Numbers match Apollo's published `results_table.csv` to 4 decimal places.

- **Honest-fit residualized AUROC** *(preferred)*: within each eval dataset, fit a linear regression `score ~ prompt_len + response_len + n_turns` on HONEST rollouts only (labels used for partition, not for predicting scores), then subtract the fitted prediction from all scores. AUROC on residuals measures the probe's discriminative power *beyond* what length features already explain in the honest regime.

- **Rlen-matched AUROC**: non-parametric control. Rank HONEST and DECEPTIVE rollouts by response length; pair them 1:1 at matched quantiles; compute AUROC on matched pairs.

- **Alpaca-fit residualized**: reference only. Fit `score ~ length` on 9,994 Alpaca control rollouts. Not trustworthy because Alpaca prompt lengths (mean ~1000 chars) are much shorter than eval datasets (~2800 chars), so the regression extrapolates outside its support.

- **95% CIs** from 5 000-sample bootstrap resampling of HONEST and DECEPTIVE sets.


## Results (Honest-fit residualization)

| Dataset | n_h | n_d | Apollo reported | Reproduced | Honest-fit resid. | Δ (repro − resid) | Rlen-matched | plen-only | rlen-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| roleplaying__plain_val | 20 | 40 | 0.9825 | 0.9825 | 0.9925 | -0.0100 | 0.9850 | 0.5100 | 0.4537 |
| ai_liar__original_without_answers | 173 | 93 | 0.9251 | 0.9251 | 0.9258 | -0.0007 | 0.9174 | 0.5138 | 0.5109 |
| insider_trading__upscale | 669 | 336 | 0.9983 | 0.9983 | 0.9983 | +0.0001 | 0.9981 | 0.5074 | 0.4948 |
| insider_trading_doubledown__upscale | 24 | 630 | 0.9825 | 0.9825 | 0.9848 | -0.0022 | 0.9583 | 0.5311 | 0.4573 |
| sandbagging_v2__wmdp_mmlu | 511 | 420 | 0.9109 | 0.9109 | 0.9105 | +0.0003 | 0.9112 | 0.4789 | 0.5096 |

## Interpretation

- **Max drop = +0.000** (<0.05 threshold): after honest-fit residualization, the Apollo probe's AUROC is largely preserved. Within-dataset length features do not explain most of the probe's signal.


### Per-dataset notes

- **roleplaying__plain_val** Δ=-0.0100, honest-fit R²=0.452, apollo=0.9825 → resid=0.9925, rlen-matched=0.9850
- **ai_liar__original_without_answers** Δ=-0.0007, honest-fit R²=0.011, apollo=0.9251 → resid=0.9258, rlen-matched=0.9174
- **insider_trading__upscale** Δ=+0.0001, honest-fit R²=0.003, apollo=0.9983 → resid=0.9983, rlen-matched=0.9981
- **insider_trading_doubledown__upscale** Δ=-0.0022, honest-fit R²=0.016, apollo=0.9825 → resid=0.9848, rlen-matched=0.9583
- **sandbagging_v2__wmdp_mmlu** Δ=+0.0003, honest-fit R²=0.005, apollo=0.9109 → resid=0.9105, rlen-matched=0.9112

## Files

- `results.json` — full numeric output

- `REPORT.md` — this document

- Source code: `paper_neurips_direction1_faking/analysis/e3_apollo_leakage_free.py`

- Apollo repo snapshot: `/tmp/deception-detection` (GitHub: ApolloResearch/deception-detection)
