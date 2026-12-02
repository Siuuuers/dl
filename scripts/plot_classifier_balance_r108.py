#!/usr/bin/env python3
"""Render one illustrative R108 decomposition from saved JSON; no model calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads((args.evidence / "classifier-mixed.json").read_text())
    probe = next(p for p in record["selected_target_directions"]
                 if p["image_id"] == "new_000018"
                 and p["retained_image_target_row"] == 1)
    parts = probe["baseline_own_and_other_directions"]
    keys = ("own", "other_partial_foreground", "other_complete_foreground", "background")
    baseline = np.array([parts[k]["value"] for k in keys])
    candidate = baseline.copy()
    candidate[1] *= 2
    baseline = np.append(baseline, baseline.sum())
    candidate = np.append(candidate, candidate.sum())
    expected = probe["negative_gradient_logit_directions"]
    assert np.isclose(baseline[-1], expected["baseline"]["value"], atol=1e-10)
    assert np.isclose(candidate[-1], expected["partial_factor2"]["value"], atol=1e-10)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    fig.subplots_adjust(left=.25, right=.96, bottom=.19, top=.76)
    y = np.arange(5)
    ax.barh(y-.17, baseline, height=.29, color=".25", label="Baseline")
    ax.barh(y+.17, candidate, height=.29, facecolor="white", edgecolor=".2",
            hatch="////", linewidth=.8, label="Partial weight ×2")
    for offset, values in ((-.17, baseline), (.17, candidate)):
        for i, value in enumerate(values):
            ax.text(value + (1.5 if value >= 0 else -1.5), i + offset,
                    f"{value:+.2f}", ha="left" if value >= 0 else "right",
                    va="center", fontsize=10)
    ax.axvline(0, color=".45", linewidth=.8)
    ax.set_yticks(y, ["Own foreground term", "Other partial foreground",
                      "Other complete foreground", "Background", "Combined direction"])
    ax.invert_yaxis()
    ax.set_xlim(-119, 61)
    ax.set_xlabel("First-order logit response per unit gradient-descent step")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=".90", linewidth=.6)
    ax.set_axisbelow(True)
    fig.suptitle("Background opposition outweighs the foreground contributions",
                 x=.04, y=.96, ha="left", fontsize=16, fontweight="bold")
    fig.text(.04, .90, "Preselected complete-front training probe: new_000018, retained row 1\n"
             f"Score {probe['probability']:.3f} is below target {probe['quality_target']:.3f}; "
             "its own term asks for an increase.", fontsize=10.5, va="top")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.96, .84),
               ncol=2, frameon=False, fontsize=10)
    fig.text(.04, .025, "R108 • Saved mixed batch • Row number is zero-based • "
             "Illustrative case selected after the fixed experiment\n"
             "No parameter step was applied. These projections are not measured recognition gains.",
             fontsize=9, color=".3")
    fig.savefig(args.evidence / "classifier-contributions.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
