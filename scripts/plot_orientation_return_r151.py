#!/usr/bin/env python3
"""Plot the public R151 primary-head decomposition without private data."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence/orientation-return-r151"
ROLES = ("reference", "candidate")
COLORS = {"blue": "#426E92", "light_blue": "#B6CEDF", "gold": "#CD9852", "gray": "#BDC3CA"}
MISS_CATEGORIES = (
    ("raw_box_geometry_absent", "Raw box geometry absent", COLORS["gray"]),
    ("confidence_gate", "Confidence gate", COLORS["blue"]),
    ("postclip_selection", "Postclip selection", COLORS["gold"]),
)
EXTRA_CATEGORIES = (
    ("valid_other_zero_overlap", "Zero overlap", COLORS["blue"]),
    ("valid_other_positive_overlap_below_match", "Positive overlap, IoU < 0.50", COLORS["light_blue"]),
    ("duplicate", "Duplicate", COLORS["gold"]),
    ("invalid_geometry", "Invalid geometry (zero in both arms)", COLORS["gray"]),
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load_public(path):
    raw = Path(path).read_bytes()
    result = json.loads(raw)
    need(result["schema"] == "orientation-return-r151-results-v1" and result["status"] == "complete",
         "A completed public R151 result is required")
    primary = result["groups"]["all30"]["one2one"]
    need(primary["photographs"] == 30 and primary["fronts"] == 910, "The fixed C30 census differs")
    controls = primary["controls"]
    for role in ROLES:
        arm = controls[role]
        misses = arm["box_support"]["miss_support_bottlenecks"]
        extras = arm["extras"]["counts"]
        for values in (misses, extras):
            need(all(type(value) is int and value >= 0 for value in values.values()), "Invalid category count")
        shown = {key for key, _, _ in MISS_CATEGORIES}
        need(all(value == 0 for key, value in misses.items() if key not in shown),
             "A nonzero miss stage would be omitted from this figure")
        need(set(extras) == {key for key, _, _ in EXTRA_CATEGORIES}, "The extra partition differs")
        need(sum(misses.values()) == arm["metrics"]["fn"]
             and sum(extras.values()) == arm["metrics"]["fp"], "Categories do not reconcile with fixed totals")
        need(extras["invalid_geometry"] == 0, "Revise the zero-invalid legend for changed data")
    return controls, hashlib.sha256(raw).hexdigest()


def panel(ax, counts, categories, title):
    totals = {role: sum(counts[role].values()) for role in ROLES}
    upper = math.ceil(max(totals.values()) * 1.18 / 10) * 10
    for y, role in zip((1, 0), ROLES):
        left = 0
        for key, _, color in categories:
            value = counts[role][key]
            if value:
                ax.barh(y, value, left=left, height=.32, color=color, edgecolor="white", linewidth=.7, zorder=3)
                center = left + value / 2
                if value >= 7:
                    ax.text(center, y, str(value), ha="center", va="center", fontsize=12,
                            color="white" if color == COLORS["blue"] else "#18222B", fontweight="semibold")
                else:
                    ax.plot((center, center), (y + .17, y + .26), color="#64717C", linewidth=.8, zorder=4)
                    ax.text(center, y + .28, str(value), ha="center", va="bottom", fontsize=11, color="#18222B")
            left += value
        ax.text(left + 1.5, y, f"{totals[role]} total", ha="left", va="center", fontsize=12,
                color="#18222B", fontweight="semibold")
    ax.set_title(title, loc="left", fontsize=14, fontweight="semibold", pad=13)
    ax.set_yticks((1, 0), ("Reference", "Candidate"))
    ax.set_ylim(-.48, 1.53)
    ax.set_xlim(0, upper)
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.set_xlabel("Number of fronts" if title == "Missed fronts" else "Number of outputs", labelpad=10)
    ax.grid(axis="x", color="#E6EAED", linewidth=.8, zorder=0)
    ax.tick_params(axis="both", length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(handles=[Patch(facecolor=color, label=label) for _, label, color in categories],
              loc="upper left", bbox_to_anchor=(0, -.29), frameon=False,
              borderaxespad=0, handlelength=1.3, labelspacing=.6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=EVIDENCE / "results.json")
    parser.add_argument("--output", type=Path, default=EVIDENCE / "r151-results.png")
    args = parser.parse_args()
    controls, source_sha = load_public(args.results)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.labelsize": 11,
                         "xtick.labelsize": 11, "ytick.labelsize": 12, "legend.fontsize": 11,
                         "text.color": "#18222B", "axes.labelcolor": "#35424D",
                         "xtick.color": "#56636E", "ytick.color": "#35424D"})
    fig = plt.figure(figsize=(14.4, 6.8), facecolor="white")
    grid = fig.add_gridspec(1, 2, left=.083, right=.97, bottom=.42, top=.75, wspace=.38)
    missed = {role: controls[role]["box_support"]["miss_support_bottlenecks"] for role in ROLES}
    extras = {role: controls[role]["extras"]["counts"] for role in ROLES}
    panel(fig.add_subplot(grid[0, 0]), missed, MISS_CATEGORIES, "Missed fronts")
    panel(fig.add_subplot(grid[0, 1]), extras, EXTRA_CATEGORIES, "Extra outputs")
    fig.text(.083, .94, "R151 | Primary-head error decomposition", fontsize=18, fontweight="semibold")
    fig.text(.083, .887, "Unchanged recognition rules  ·  30 photographs  ·  910 annotated fronts", fontsize=12)
    fig.text(.083, .842, "Lower is better in both panels. The paired rotation treatment fails the joint-improvement criterion.",
             fontsize=11, color="#56636E")
    fig.text(.083, .125, "Zero overlap means IoU = 0 with every annotation; it does not identify semantic background.", fontsize=11)
    fig.text(.083, .082, "Unshown miss stages are zero in both arms. Results use the reused developmental C30 collection.",
             fontsize=11, color="#56636E")
    fig.text(.083, .039, "Reference: zero-angle views. Candidate: −20°, 0°, +20° mixture. Source: authenticated saved outputs; no new detector runs.",
             fontsize=11, color="#56636E")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor="white",
                metadata={"Title": "R151 primary-head error decomposition", "SourceSHA256": source_sha,
                          "SourceSchema": "orientation-return-r151-results-v1"})
    plt.close(fig)
    print(json.dumps({"output": str(args.output.resolve()), "results_sha256": source_sha,
                      "figure_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
