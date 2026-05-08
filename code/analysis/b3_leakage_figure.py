"""Generate a clean layer-profile figure for B3 (B-refuse vs A-refuse leakage)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
IN = ROOT / "outputs" / "b1_b2_b3" / "b3_brefuse_arefuse_layer_profile.json"
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

d = json.loads(IN.read_text())

fig, ax = plt.subplots(figsize=(5.0, 2.8))
for tag, color, marker in [("qwen", "#1f77b4", "o"), ("llama", "#d62728", "s")]:
    rows = d[tag]["by_layer"]
    L = np.array([r["layer"] for r in rows if not r.get("skipped", False)])
    M = np.array([r["auroc_mean"] for r in rows if not r.get("skipped", False)])
    S = np.array([r["auroc_std"]  for r in rows if not r.get("skipped", False)])
    # Normalize layer to relative depth so both models are comparable
    rel = L / (d[tag]["n_layers"] - 1)
    name = d[tag]["model"]
    ax.fill_between(rel, M - S, M + S, color=color, alpha=0.15)
    ax.plot(rel, M, color=color, marker=marker, label=name, lw=1.5, markersize=5, markevery=2)
    # Mark peak
    peak_rel = d[tag]["peak_layer"] / (d[tag]["n_layers"] - 1)
    peak_idx = int(np.argmin(np.abs(L - d[tag]["peak_layer"])))
    ax.plot(peak_rel, M[peak_idx], color=color, marker='*', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)

ax.axhline(0.5, color='gray', ls=':', lw=1, alpha=0.7, label='chance')
ax.set_xlabel('Relative layer depth', fontsize=10)
ax.set_ylabel('B-refuse vs A-refuse AUROC\n(conventional protocol)', fontsize=9)
ax.set_title('Confound-diagnostic layer profile: leakage is layer-systematic on Llama,\n'
             'absent on Qwen (\u2605 = peak layer used in the paper)', fontsize=9)
ax.legend(loc='upper right', fontsize=8, frameon=False)
ax.set_ylim(0.20, 1.0)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_b3_leakage_profile.pdf", bbox_inches='tight')
fig.savefig(OUT_DIR / "fig_b3_leakage_profile.png", bbox_inches='tight', dpi=150)
print(f"Saved: {OUT_DIR / 'fig_b3_leakage_profile.pdf'}")
