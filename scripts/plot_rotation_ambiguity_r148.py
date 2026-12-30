#!/usr/bin/env python3
"""Exact synthetic box-rotation counterexample; no image or model inputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
import numpy as np


def bounds(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


def rotate(points, angle_degrees, center):
    angle = np.deg2rad(angle_degrees)
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c, -s], [s, c]])
    return (points - center) @ matrix.T + center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rectangle = np.array([[0., 0.], [100., 0.], [100., 20.], [0., 20.]])
    trapezoid = np.array([[20., 0.], [80., 0.], [100., 20.], [0., 20.]])
    lower = np.array([[0., 20.], [100., 20.]])
    source_box = np.array([0., 0., 100., 20.])
    center = np.array([50., 10.])
    for shape in (rectangle, trapezoid):
        np.testing.assert_array_equal(bounds(shape), source_box)
        np.testing.assert_array_equal(shape[[3, 2]], lower)
    turned = [rotate(p, 20., center) for p in (rectangle, trapezoid)]
    boxes = [bounds(p) for p in turned]
    turned_lower = rotate(lower, 20., center)
    for shape in turned:
        np.testing.assert_allclose(shape[[3, 2]], turned_lower, rtol=0, atol=1e-12)
    assert not np.allclose(boxes[0], boxes[1]), "Counterexample lost its distinct boxes"
    gap = boxes[1] - boxes[0]
    np.testing.assert_allclose(gap, [0., 20*np.sin(np.deg2rad(20)),
                                    -20*np.sin(np.deg2rad(20)), 0.], atol=1e-12)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "#26343d", "axes.labelcolor": "#52616a",
                         "xtick.color": "#52616a", "ytick.color": "#52616a"})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.9), sharex=True, sharey=True)
    colors = ("#287ca3", "#ba672b")
    box_color, exact_color = "#687681", "#167c66"
    for row in range(2):
        for col, name in enumerate(("Rectangle", "Trapezoid")):
            ax = axes[row, col]
            shape = (rectangle, trapezoid)[col] if row == 0 else turned[col]
            points = lower if row == 0 else turned_lower
            enclosure = source_box if row == 0 else boxes[0]
            ax.add_patch(Polygon(shape, closed=True, facecolor=colors[col],
                                 edgecolor=colors[col], alpha=.22, linewidth=2))
            ax.plot(*np.r_[shape, shape[:1]].T, color=colors[col], linewidth=1.7)
            ax.add_patch(Rectangle(enclosure[:2], *(enclosure[2:]-enclosure[:2]),
                                   fill=False, edgecolor=box_color, linewidth=1.7,
                                   linestyle=(0, (6, 4))))
            if row == 1:
                exact = boxes[col]
                ax.add_patch(Rectangle(exact[:2], *(exact[2:]-exact[:2]), fill=False,
                                       edgecolor=exact_color, linewidth=1.8,
                                       linestyle=(0, (2, 2))))
            ax.scatter(points[:, 0], points[:, 1], color="#26343d", s=34, zorder=5)
            ax.set_title(f"{name} · {'source' if row == 0 else '+20° clockwise'}",
                         loc="left", fontsize=13, fontweight="bold", pad=10)
            ax.set_xlim(-10, 110)
            ax.set_ylim(47, -25)
            ax.set_aspect("equal")
            ax.set_xticks([0, 50, 100])
            ax.set_yticks([-20, 0, 20, 40])
            ax.grid(color="#e9edef", linewidth=.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col == 0:
                ax.set_ylabel("y (pixels)", labelpad=7)
            if row == 1:
                ax.set_xlabel("x (pixels)", labelpad=7)
            if row == 1 and col == 0:
                ax.text(50, 44, "The two box constructions coincide", ha="center",
                        va="center", fontsize=9.5, color=box_color)

    fig.suptitle("The same source labels can require different rotated boxes",
                 x=.07, y=.985, ha="left", fontsize=17, fontweight="bold")
    fig.text(.07, .943, "Exact synthetic counterexample · same box and physical lower corners",
             fontsize=11, color="#52616a")
    handles = [Patch(facecolor="#91a0aa", alpha=.22, label="Hypothetical visible shape"),
               Line2D([], [], color=box_color, linestyle=(0, (6, 4)), linewidth=1.7,
                      label="Enclosure derived from supplied box"),
               Line2D([], [], color=exact_color, linestyle=(0, (2, 2)), linewidth=1.8,
                      label="True tight box after rotation"),
               Line2D([], [], color="#26343d", marker="o", linestyle="none", markersize=5,
                      label="Shared physical lower corners")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.06, .92),
               ncol=2, frameon=False, fontsize=10, handlelength=2.8, columnspacing=2)
    fig.subplots_adjust(left=.085, right=.98, top=.79, bottom=.21, hspace=.22, wspace=.15)
    fig.text(.07, .105, "Identical source annotations: box (0, 0)–(100, 20); corners (0, 20) and (100, 20).",
             fontsize=10)
    fig.text(.07, .071,
             f"The rotated trapezoid's tight top is {gap[1]:.2f} px lower and its right edge "
             f"is {-gap[2]:.2f} px left of the source-box enclosure.", fontsize=10)
    fig.text(.07, .031, "Synthetic illustration only. These shapes are not reviewed cassette labels.",
             fontsize=9.5, color="#52616a")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)
    print(json.dumps({"source_bbox_xyxy": source_box.tolist(),
                      "source_lower_corners": lower.tolist(), "rotation_clockwise_deg": 20,
                      "rotation_center": center.tolist(),
                      "rotated_rectangle_bbox_xyxy": boxes[0].tolist(),
                      "rotated_trapezoid_bbox_xyxy": boxes[1].tolist(),
                      "trapezoid_minus_rectangle_bbox_xyxy": gap.tolist(),
                      "assertions_passed": True}, indent=2))


if __name__ == "__main__":
    main()
