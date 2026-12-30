#!/usr/bin/env python3
"""Plot the complete fixed R146 final-output endpoint results; no model calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Existing figure preserved; choose a fresh output path")
    result = json.loads(args.results.read_text())
    if result["schema"] != "r146-cached-orientation-analysis-v1" or result["status"] != "complete":
        raise ValueError("A completed R146 cached analysis is required")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    angles = [-20, -10, 0, 10, 20]
    heads = [("one2one", "Primary", "#2155a0"), ("one2many", "Alternate", "#14766a")]
    count = lambda view, head, radius: result["controls"][view][head]["final"]["pairs"][radius]["matched_complete_pairs"]
    denominator = result["panel"]["totals"]["corner_counts"]["2"]
    if denominator != 136:
        raise ValueError("Fixed pair denominator differs")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titleweight": "bold", "axes.labelcolor": "#263342",
                         "text.color": "#263342", "axes.edgecolor": "#aab4bd"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    fig.subplots_adjust(left=.085, right=.98, top=.76, bottom=.26, wspace=.18)
    fig.text(.085, .94, "Frozen orientation response", fontsize=20, weight="bold")
    fig.text(.085, .882, "136 complete corner pairs · six occupied photographs · final outputs", fontsize=11)
    for axis, radius in zip(axes, ("5", "10")):
        for head, label, color in heads:
            values = [count(f"canvas_{angle}", head, radius) for angle in angles]
            axis.plot(angles, values, "o-", label=label, color=color, linewidth=2.2,
                      markersize=6, zorder=3)
        axis.axvline(0, color="#c3ccd4", linewidth=1, linestyle=":", zorder=0)
        axis.set_title(f"Both corners within {radius} pixels", fontsize=11, pad=13)
        axis.set_xticks(angles)
        axis.set_xlabel("Clockwise rotation on the same canvas (degrees)", fontsize=9, labelpad=9)
        axis.set_ylim(0, denominator + 6)
        axis.set_yticks([0, 34, 68, 102, 136])
        axis.grid(axis="y", color="#e6ebef", linewidth=.8, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="both", length=0, pad=6)
    axes[0].set_ylabel("Matched complete pairs / 136", labelpad=9)
    axes[0].legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(1.08, 1.12))
    original = "; ".join(f"{label.lower()} {count('original', head, '5')}/{count('original', head, '10')}"
                         for head, label, _ in heads)
    fig.text(.085, .155, f"Original native-input control (5 px / 10 px): {original}.", fontsize=10)
    fig.text(.085, .108, "Angles are compared with canvas zero. Native input differs in padding, shape and grid position.", fontsize=9)
    fig.text(.085, .065, "Detector-in-sample sensitivity; these are corner-pair counts, not historical detection misses/extras.", fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white")
    plt.close(fig)
    print(json.dumps({"output": args.output.name, "angles": angles, "complete_pairs": denominator}))


if __name__ == "__main__":
    main()
