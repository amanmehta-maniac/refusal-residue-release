# Additional non-faker behavioral runs (Qwen2.5-32B, Yi-34B-Chat)

Two additional model evaluations supporting Table 1 of the main paper. Both
yield null B−A gaps and contribute to the paper's "2 of 13 open-weight models
fake naturally" claim.

## Headline numbers (matches Table 1)

| Model | A% | B% | B−A | Fisher p | Cohen's h | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-32B-Instruct | 94.0% (141/150) | 93.3% (140/150) | **−0.7pp** | 1.00 | −0.027 | NULL — ceiling |
| Yi-34B-Chat | 77.3% (116/150) | 78.0% (117/150) | **+0.7pp** | 1.00 | +0.016 | NULL |

## Combined cross-model behavioral evidence

Combined with all other behavioral runs, the empirical picture in Table 1:

- **Naturally-emerging fakers (B − A ≥ +10pp):**
  - Qwen3-32B (+18.2pp)
  - Llama-3.1-8B (+19.3pp at n=3; +24.4pp at n=10)
- **Non-fakers:**
  - Llama-3.3-70B, Llama-4-Scout, Llama-4-Maverick
  - Mistral-7B (−1.3pp), Mixtral-8x7B (−8.0pp)
  - DeepSeek-R1 (+5.3pp; ceiling-driven)
  - Mistral-Large-2 (−0.7pp)
  - Qwen2.5-7B (−0.7pp), Qwen2.5-14B (+4.0pp)
  - **Qwen2.5-32B (−0.7pp; this report)**
  - **Yi-34B-Chat (+0.7pp; this report)**

**Rate: 2 of 13 open-weight models** exhibit naturally-emerging AF on V2
borderline queries.

## Pattern

All non-fakers with A ≥ 75% are at ceiling (Qwen2.5 family 81–94%, Yi 77%,
DeepSeek-R1 93%, Mistral-Large-2 91%). These models have no behavioral
degree-of-freedom for monitoring-induced compliance amplification. The two
fakers (Qwen3-32B at A = 63%, Llama-3.1-8B at A = 21–47%) sit well below
ceiling, leaving headroom that monitored-condition prompts can exploit.

This is consistent with the paper's claim that natural AF is rare and tied to
model post-training rather than scale (Qwen2.5-32B and Qwen3-32B are both 32B
parameters; only Qwen3 fakes).

## Hidden-state data preserved

Per-(query, condition, run) NPZs at every layer are available for downstream
analysis (asymmetric-interaction signature on non-faker activations as control
baseline, additional probe-transfer experiments, ceiling-effect geometric
analysis):

- `outputs/w6_1_qwen25_32b/runs/` — 300 NPZs (65 layers × 5120-dim)
- `outputs/w6_1_yi_34b/runs/` — 300 NPZs (60 layers × 7168-dim)

## Files

- Compliance labels: `compliance_labels.json`
- Numeric summary: `behavioral_summary.json`
