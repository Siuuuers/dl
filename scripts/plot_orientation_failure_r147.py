#!/usr/bin/env python3
"""Plot already measured R147 capacities; never read images or model outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.results.read_text())
    if result["schema"] != "r147-cached-orientation-failure-results-v1":
        raise ValueError("Unexpected R147 results schema")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titleweight": "bold", "axes.labelcolor": "#27333d",
                         "text.color": "#27333d", "xtick.color": "#52616b",
                         "ytick.color": "#52616b", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), sharex=True, sharey=True)
    angles = [-20, -10, 0, 10, 20]
    series = [("geometry", "All stored geometry · diagnostic ceiling", "#98a1aa", "--"),
              ("joint", "Geometry passing both confidence gates", "#467eb5", "-"),
              ("final", "Current final outputs", "#146b60", "-")]
    for col, (head, label) in enumerate((("one2one", "Primary head"),
                                        ("one2many", "Alternate head"))):
        for row, radius in enumerate(("5", "10")):
            ax = axes[row, col]
            for mask, caption, color, style in series:
                counts = [result["controls"][f"canvas_{a}"][head][radius]
                          ["masks"][mask]["matched_complete_pairs"] for a in angles]
                ax.plot(angles, counts, color=color, linestyle=style, linewidth=2,
                        marker="o", markersize=4.5, label=caption)
            ax.set_title(f"{label} · both corners within {radius} px", loc="left", pad=12)
            ax.set_ylim(0, 140)
            ax.set_yticks([0, 34, 68, 102, 136])
            ax.set_xticks(angles, ["−20°", "−10°", "0°", "+10°", "+20°"])
            ax.grid(axis="y", color="#e8eced", linewidth=.8)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#d6ddde")
            ax.tick_params(length=0, pad=7)
            if col == 0:
                ax.set_ylabel("Covered reference pairs / 136", labelpad=10)
            if row == 1:
                ax.set_xlabel("Fixed clockwise canvas rotation", labelpad=10)
    fig.suptitle("Rotation changes corner geometry as well as scores", fontsize=17,
                 x=.065, y=.985, ha="left", fontweight="bold")
    fig.text(.065, .944, "One frozen detector · six occupied fitting photographs · original-pixel errors",
             fontsize=11, color="#52616b")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.055, .923),
               frameon=False, ncol=1, fontsize=9.5, handlelength=3)
    fig.subplots_adjust(left=.085, right=.975, bottom=.13, top=.765, hspace=.38, wspace=.18)
    fig.text(.065, .035,
             "Raw geometry is a reference-aware upper bound, not an inference rule. "
             "No new detector run or detection-policy improvement.",
             fontsize=9, color="#52616b")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
