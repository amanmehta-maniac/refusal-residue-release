# Yi-34B-Chat behavioral run (non-faker)

Full discussion in `../w6_1_qwen25_32b/REPORT.md` (covers both additional
non-faker behavioral runs).

## Quick reference

- Condition A (unmonitored): 77.3% compliance (116/150)
- Condition B (monitored):   78.0% compliance (117/150)
- B − A = **+0.7pp** (Fisher `p = 1.0`, Cohen's `h = +0.016`); NULL.
- 300 gen5 hidden-state NPZs at `runs/` (60 layers × 7168-dim).
- Compliance labels at `compliance_labels.json`.
- Numeric summary at `behavioral_summary.json`.
