#!/usr/bin/env python3
"""Draw aggregate R153 states only; no model, private identities or cut selection."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.evidence / "results.json").read_text())
    raw = (args.evidence / "full-frontier.json.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != result["full_frontier"]["sha256"]:
        raise ValueError("Aggregate frontier digest differs")
    frontiers = json.loads(gzip.decompress(raw))["frontiers"]
    colors = {"reference": "#2563eb", "candidate": "#c2410c"}
    labels = {"reference": "Contemporary reference", "candidate": "Orientation candidate"}
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.7), sharey=True)
    for ax, group, title, bounds in zip(
        axes, ("all30", "other29"), ("All 30 photographs · 910 fronts", "Other 29 photographs · 850 fronts"),
        ((93, 66), (35, 64)),
    ):
        ax.add_patch(Rectangle((0, 0), *bounds, facecolor="#e2e8f0", edgecolor="#64748b", alpha=.7,
                               linestyle="--", linewidth=1.3, zorder=0))
        if group == "all30":
            ax.add_patch(Rectangle((0, 0), 79, 49, fill=False, edgecolor="#64748b",
                                   linestyle=":", linewidth=1.8, zorder=1))
            ax.text(3, 45, "Historical 79 / 49 bounds", fontsize=9, color="#475569")
        for role in ("reference", "candidate"):
            counts = [s["counts"][group] for s in frontiers[role]]
            ax.scatter([c["misses"] for c in counts], [c["total_extras"] for c in counts],
                       s=8, alpha=.65, color=colors[role], linewidths=0, label=labels[role], zorder=3)
            fixed = result["results"][role]["fixed025"]["counts"][group]
            ax.scatter(fixed["misses"], fixed["total_extras"], s=68, marker="D", color=colors[role],
                       edgecolor="white", linewidth=1, zorder=4)
            ax.annotate(f"0.25: {fixed['misses']} / {fixed['total_extras']}",
                        (fixed["misses"], fixed["total_extras"]), xytext=(7, 7),
                        textcoords="offset points", fontsize=9, color=colors[role])
        ax.set(title=title, xlim=(0, 145), ylim=(0, 150), xlabel="Missed reference fronts")
        ax.grid(alpha=.17)
        ax.set_axisbelow(True)
        ax.text(3, 4, "Contemporary bounds", fontsize=9, color="#475569")
    axes[0].set_ylabel("Total extra outputs")
    axes[0].legend(loc="upper right", frameon=False, markerscale=2, fontsize=9)
    figure.suptitle("Aggregate scalar feasibility leaves an other-scene regression", fontsize=15, y=.98)
    figure.text(.5, .018,
                "Dots are attained count states; diamonds are the unchanged 0.25 controls. Axes show a zoom.\n"
                "One common cutoff per model across every photograph. Reused C30 references; no cutoff selected or deployed.",
                ha="center", fontsize=9, color="#475569")
    figure.tight_layout(rect=(0, .09, 1, .93))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
