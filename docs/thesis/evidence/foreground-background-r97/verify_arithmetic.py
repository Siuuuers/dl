#!/usr/bin/env python3
"""Independently recheck saved R97 derivatives/Gram arithmetic with NumPy only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected, message, rtol=1e-10, atol=1e-10):
    if not np.allclose(actual, expected, rtol=rtol, atol=atol):
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--driver", type=Path, required=True)
    args = parser.parse_args(); folder = args.folder
    validation, summary = read(folder / "validation.json"), read(folder / "summary.json")
    assert validation["status"] == "passed" and sha(args.driver) == validation["script_sha256"]
    for name, spec in validation["artifacts"].items():
        path = folder / name
        assert path.stat().st_size == spec["bytes"] and sha(path) == spec["sha256"], name
    c2, c1, fg = np.array([1., 1., 1., 0.]), np.array([1., 1., 0., 1.]), np.array([0., 1., 0., 0.])
    gradients, targets, checks = [], [], []
    for graph in summary["graphs"]:
        role, kind = graph["role"], graph["batch_kind"]
        name = role + "-" + kind; record = read(folder / name / "record.json")
        assert record["complete_state_restored"] and record["state_sha256_before"] == record["state_sha256_after"]
        with np.load(folder / name / "raw.npz", allow_pickle=False) as raw:
            gram = raw["parameter_gram"].copy(); connected = raw["parameter_connected"]
            class_grad = raw["classifier_component_gradients"].astype(np.float64)
            jac = raw["selected_logit_classifier_jacobians"].astype(np.float64)
            assert np.isfinite(gram).all() and np.array_equal(gram, gram.swapaxes(1, 2))
            scales = np.maximum(np.abs(gram).max(axis=(1, 2)), 1)
            assert (np.linalg.eigvalsh(gram)[:, 0] >= -1e-9 * scales).all()
            assert not connected[record["backbone_parameter_indices"], 1:].any()
            assert np.count_nonzero(gram[record["backbone_parameter_indices"], 1:, :]) == 0
            class_gram = gram[record["classifier_parameter_indices"]].sum(0)
            close(class_grad @ class_grad.T, class_gram, "Saved classifier Gram differs")
            for group, g in (("classifier", class_gram), ("all_parameters", gram.sum(0))):
                for objective, coef in (("beta2", c2), ("beta1", c1)):
                    expected = record[group]["foreground_vs_complete"][objective]
                    fg_norm, total_norm = math.sqrt(float(fg @ g @ fg)), math.sqrt(float(coef @ g @ coef))
                    dot = float(fg @ g @ coef)
                    close([fg_norm, total_norm, dot, dot / (fg_norm * total_norm)],
                          [expected[k] for k in ("left_norm", "right_norm", "dot", "cosine")], "Complete-gradient arithmetic differs")
            z, q = raw["one2one/logits"].astype(np.float64), raw["one2one/q"].astype(np.float64)
            mask = raw["one2one/foreground"]
            assert np.isfinite(z).all() and np.isfinite(q).all() and (q[~mask] == 0).all()
            p = 1 / (1 + np.exp(-z)); bce = np.logaddexp(0, z) - q * z
            scale = record["loss_scaling"]["weighted_classification_scale"]
            expected_fg = np.where(mask[..., None], (p-q) * ((p-q)**2 + 2*p*(1-p)*bce) * scale, 0)
            bg_bce = np.logaddexp(0, z)
            beta1 = p * (p + (1-p) * bg_bce)
            beta2 = p**2 * (p + 2*(1-p)*bg_bce)
            expected_delta = np.where(mask[..., None], 0, (beta1-beta2) * scale)
            actual_fg, actual_delta = raw["one2one/direct_foreground_logit_gradient"], raw["one2one/direct_background_delta_logit_gradient"]
            close(actual_fg, expected_fg, "Foreground analytic derivative differs", rtol=2e-5, atol=1e-7)
            close(actual_delta, expected_delta, "Background analytic derivative differs", rtol=2e-5, atol=1e-7)
            assert np.count_nonzero(actual_delta[mask]) == 0
            for row in record["selected_target_directions"]:
                if row["status"] != "measured":
                    continue
                bi, anchor = row["batch_image_index"], row["anchor"]
                assert mask[bi, anchor] and raw["one2one/owner"][bi, anchor] == row["retained_image_target_row"]
                assert q[bi, anchor, 0] > 0
                component_dirs = -(class_grad @ jac[row["jacobian_array_row"]])
                close(component_dirs, [row["negative_gradient_logit_direction_by_component"][k] for k in record["components"]], "Jacobian component dot differs")
                directions = {"beta2": float(c2 @ component_dirs), "beta1": float(c1 @ component_dirs)}
                for objective, value in directions.items():
                    close(value, row["negative_complete_gradient_logit_direction"][objective], "Selected-logit direction differs")
                    clip = record["all_parameters"]["prospective_single_batch_clip_factor"][objective]
                    if clip is not None:
                        norm = record["all_parameters"]["foreground_vs_complete"][objective]["right_norm"]
                        close(clip, min(1, 10 / (norm + 1e-6)), "Single-batch clip factor differs")
                        close(value * clip, row["prospective_single_batch_clipped_logit_direction"][objective], "Clipped direction differs")
                targets.append({"role": role, "batch_kind": kind, "saved_global_target_row": row["saved_batch_global_target_row"],
                    "image_id": row["image_id"], "retained_image_target_row": row["retained_image_target_row"], "anchor": anchor,
                    "p": row["probability"], "q": row["quality_target"], "own_fg_dloss_dlogit": row["direct_foreground_dloss_dlogit"],
                    "logit_direction_beta2": directions["beta2"], "logit_direction_beta1": directions["beta1"],
                    "up_to_down_flip": directions["beta2"] > 0 > directions["beta1"]})
            checks.append({"graph": name, "saved_vector_gram_and_directional_dot_checks": "passed",
                "foreground_analytic_max_abs_error": float(np.abs(actual_fg - expected_fg).max()),
                "background_delta_analytic_max_abs_error": float(np.abs(actual_delta - expected_delta).max()),
                "actual_foreground_zero_q_anchors": int((mask & (q[..., 0] == 0)).sum())})
        c, full = record["classifier"], record["all_parameters"]
        gradients.append({"role": role, "batch_kind": kind, "fg_norm": c["component_norms"]["one2one_foreground_beta2"],
            **{f"bg{beta}_{metric}": c[f"foreground_vs_background_beta{beta}"][metric] for beta in (2, 1) for metric in ("right_norm", "dot", "cosine")},
            **{f"fg_dot_complete_beta{beta}": c["foreground_vs_complete"][f"beta{beta}"]["dot"] for beta in (2, 1)},
            **{f"full_norm_beta{beta}": full["foreground_vs_complete"][f"beta{beta}"]["right_norm"] for beta in (2, 1)},
            **{f"single_batch_clip_beta{beta}": full["prospective_single_batch_clip_factor"][f"beta{beta}"] for beta in (2, 1)}})
    assert len(checks) == 4 and len(targets) == 12
    for name, rows in (("gradient-summary.csv", gradients), ("selected-target-directions.csv", targets)):
        with (folder / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n"); writer.writeheader(); writer.writerows(rows)
    report = {"status": "passed", "verification_script_sha256": sha(Path(__file__)), "checks": checks,
        "selected_positive_logits": len(targets), "up_to_down_flips": sum(r["up_to_down_flip"] for r in targets),
        "all_selected_p_below_q": all(r["p"] < r["q"] for r in targets),
        "all_selected_own_foreground_derivatives_negative": all(r["own_fg_dloss_dlogit"] < 0 for r in targets),
        "all_selected_beta1_directions_lower_than_beta2": all(r["logit_direction_beta1"] < r["logit_direction_beta2"] for r in targets),
        "all_aggregate_foreground_dot_complete_positive": all(r[f"fg_dot_complete_beta{b}"] > 0 for r in gradients for b in (1, 2)),
        "new_model_forwards": 0, "new_backwards": 0, "new_optimizer_updates": 0,
        "limits": "Independent arithmetic and analytic logit-derivative verification of saved native results; no second parameter-backward execution.",
        "derived_artifacts": {name: {"sha256": sha(folder / name), "bytes": (folder / name).stat().st_size}
            for name in ("gradient-summary.csv", "selected-target-directions.csv")}}
    (folder / "arithmetic-verification.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
