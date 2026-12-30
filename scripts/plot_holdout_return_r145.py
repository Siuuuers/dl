#!/usr/bin/env python3
"""Plot the fixed R145 aggregate controls and photograph concentration."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence/holdout-return-r145"


def main():
    data = json.loads((EVIDENCE / "results.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    controls = ["primary", "alternate", "primary_plus_all_residuals"]
    names = ["Primary", "Alternate alone", "Primary + all residuals"]
    for shift, key, label, color in [(-.18, "fn", "Misses", "#527486"),
                                    (.18, "fp", "Extras", "#B6794D")]:
        values = [data["controls"][name]["metrics"][key] for name in controls]
        bars = axes[0].barh([i + shift for i in range(3)], values, .32, label=label, color=color)
        axes[0].bar_label(bars, labels=[f"{value} {label.lower()}" for value in values], padding=5, fontsize=10)
    axes[0].set_yticks(range(3), names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 115)
    axes[0].set_xlabel("Outputs / reference fronts")
    axes[0].set_title("Fixed controls · 30 photographs\n910 reference fronts", loc="left", pad=18, fontsize=12)
    counts = data["support_concentration"]["positive"]["counts_descending"]
    bars = axes[1].barh(range(len(counts)), counts, color=["#527486"] + ["#BDC9CE"] * (len(counts) - 1))
    axes[1].bar_label(bars, padding=5, fontsize=11)
    axes[1].set_yticks(range(len(counts)), [f"Photo rank {i + 1}" for i in range(len(counts))])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 53)
    axes[1].set_xlabel("Unambiguous useful residual proposals")
    axes[1].set_title("Recovery opportunities by photograph\n46 of 52 come from one photograph", loc="left", pad=18, fontsize=12)
    for ax in axes:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.13)
        ax.set_axisbelow(True)
    fig.text(.02, .025, "Recorded R144 outputs replayed at the original rules. Descriptive development evidence; no learned helper or model promotion.",
             fontsize=9, color="#4B555A")
    fig.tight_layout(rect=(0, .07, 1, 1), w_pad=2)
    fig.savefig(EVIDENCE / "r145-results.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
