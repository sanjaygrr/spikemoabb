"""Figures from results/: AUC per subject and spike activity."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
scores = pd.read_csv(out / "scores.csv")
act = pd.read_csv(out / "activity.csv")

order = ["CSP+LDA", "CSP+LIF (SNN)", "LIF end-to-end (SNN)"]
colors = {"CSP+LDA": "#6b7280", "CSP+LIF (SNN)": "#2563eb", "LIF end-to-end (SNN)": "#f59e0b"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 1]})

per_subject = scores.groupby(["pipeline", "subject"])["score"].mean().unstack(0)[order]
per_subject.plot.bar(ax=ax1, color=[colors[p] for p in order], width=0.8)
ax1.axhline(0.5, color="k", lw=0.8, ls=":")
ax1.set_ylim(0.4, 1.0)
ax1.set_xlabel("Subject (BNCI2014_001)")
ax1.set_ylabel("ROC AUC, within-session 5-fold")
ax1.set_title("Left vs right hand motor imagery")
ax1.legend(frameon=False, fontsize=9)

snn = [p for p in order if p in set(act.pipeline)]
rate = act.groupby("pipeline")["spikes_per_trial"].mean()[snn]
ax2.bar(range(len(snn)), rate.values, color=[colors[p] for p in snn])
ax2.set_xticks(range(len(snn)), [p.replace(" (SNN)", "") for p in snn])
ax2.set_ylabel("Spikes per trial (mean)")
ax2.set_title("Activity reaching the readout")

for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(out / "results.png", dpi=160)
print("saved", out / "results.png")
