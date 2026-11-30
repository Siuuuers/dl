#!/usr/bin/env python3
"""Check a conditional background-only BCE/QFL mixture on synthetic logits.

This is fixed-target scalar mathematics, not a model or training experiment.
The foreground flag is native assignment membership, not evaluation status.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


WEIGHT = 0.5
OBJECTIVES = ("bce", "qfl", "global_mixture", "background_mixture")


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def validate(q, foreground):
    if not 0 <= q <= 1 or not isinstance(foreground, bool):
        raise ValueError("Expected a finite [0,1] target and native Boolean foreground flag")
    if not foreground and q != 0:
        raise ValueError("Native unassigned anchors must have zero class target")


def objective(z, q, foreground, name):
    validate(q, foreground)
    p = sigmoid(z)
    c = max(z, 0.0) + math.log1p(math.exp(-abs(z))) - q * z
    focal = (p - q) ** 2 * c
    if name == "bce":
        return c
    if name == "qfl":
        return focal
    if name == "global_mixture":
        return (1 - WEIGHT) * focal + WEIGHT * c
    if name == "background_mixture":
        return focal if foreground else (1 - WEIGHT) * focal + WEIGHT * c
    raise ValueError(name)


def derivatives(z, q, foreground):
    validate(q, foreground)
    p = sigmoid(z)
    c = max(z, 0.0) + math.log1p(math.exp(-abs(z))) - q * z
    d = p - q
    focal = d * (d * d + 2 * p * (1 - p) * c)
    mixture = (1 - WEIGHT) * focal + WEIGHT * d
    return dict(bce=d, qfl=focal, global_mixture=mixture,
                background_mixture=focal if foreground else mixture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # Central differences provide an independent check of the analytic gradient.
    # Background has q=0, whereas foreground fixtures deliberately include q=0.
    fixtures = [(0.0, False)] + [(q, True) for q in (0., .1, .25, .6, .9, 1.)]
    probabilities = (.001, .01, .05, .25, .3, .6, .8, .95, .99, .999)
    step, tolerance = 1e-5, 3e-9
    errors, sign_checks, foreground_checks = [], 0, 0
    for q, foreground in fixtures:
        for p in probabilities:
            z = math.log(p / (1 - p))
            g = derivatives(z, q, foreground)
            for name in OBJECTIVES:
                fd = (objective(z + step, q, foreground, name)
                      - objective(z - step, q, foreground, name)) / (2 * step)
                error = abs(fd - g[name])
                if error > tolerance:
                    raise AssertionError((name, p, q, foreground, fd, g[name], error))
                errors.append(error)
                if abs(p - q) > 1e-12:
                    assert g[name] * (p - q) > 0
                    sign_checks += 1
            if foreground:
                assert g["background_mixture"] == g["qfl"]
                assert objective(z, q, True, "background_mixture") == objective(z, q, True, "qfl")
                foreground_checks += 1

    cases = [
        ("unassigned_at_operating_cutoff", .25, 0., False,
         "Background-only and global mixtures restore some native downward pressure."),
        ("assigned_zero_target", .25, 0., True,
         "Foreground membership keeps QFL exactly. Testing q==0 would select the wrong treatment."),
        ("assigned_positive_below_target", .3, .6, True,
         "Background-only mixture preserves the direct upward QFL logit derivative."),
        ("assigned_positive_above_target", .8, .6, True,
         "Background-only mixture preserves the direct downward QFL logit derivative."),
        ("assigned_at_positive_target", .6, .6, True,
         "Two candidates at this same above-cutoff optimum need not lose either score under any objective."),
        ("evaluation_match_but_native_unassigned", .30, 0., False,
         "Synthetic counterexample: native background is not equivalent to an evaluation false positive."),
        ("hard_background", .99, 0., False,
         "A convex mixture can reduce QFL pressure where QFL already exceeds BCE."),
    ]
    examples = []
    for name, p, q, foreground, meaning in cases:
        z = math.log(p / (1 - p))
        row = dict(case=name, probability=p, target=q, native_foreground=foreground,
                   **derivatives(z, q, foreground), interpretation=meaning)
        examples.append(row)
    bg = examples[0]
    assert math.isclose(bg["qfl"] / bg["bce"], .17038077716941785, abs_tol=1e-14)
    assert math.isclose(bg["background_mixture"] / bg["bce"], .585190388584709, abs_tol=1e-14)
    assert examples[-1]["background_mixture"] < examples[-1]["qfl"]
    assert all(abs(examples[4][name]) < 1e-15 for name in OBJECTIVES)
    rejected_invalid_background = False
    try:
        objective(0., .6, False, "background_mixture")
    except ValueError:
        rejected_invalid_background = True
    assert rejected_invalid_background

    low_score = []
    for p in (1e-2, 1e-3, 1e-4, 1e-5):
        g = derivatives(math.log(p / (1 - p)), 0., False)
        low_score.append(dict(p=p, qfl_over_3p_cubed=g["qfl"] / (3 * p ** 3),
                              background_mixture_over_half_p=g["background_mixture"] / (.5 * p)))
    assert abs(low_score[-1]["qfl_over_3p_cubed"] - 1) < 1e-5
    assert abs(low_score[-1]["background_mixture_over_half_p"] - 1) < 1e-8

    csv_path = args.output / "examples.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(examples[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(examples)
    proof = dict(
        schema="background-floor-r89-scalar-proof-v1", status="passed",
        mixture_weight=WEIGHT, synthetic_fixtures_only=True,
        model_forwards=0, optimizer_updates=0, trained_models_modified=False,
        formulas=dict(
            bce="C=softplus(z)-q*z; p=sigmoid(z); d=p-q",
            qfl="d^2*C",
            global_mixture="(1-lambda)*d^2*C+lambda*C",
            background_mixture="(1-lambda*(1-f))*d^2*C+lambda*(1-f)*C",
            gradient_qfl="d*(d^2+2*p*(1-p)*C)",
            gradient_background="(1-lambda*(1-f))*gradient_qfl+lambda*(1-f)*d"),
        independent_finite_difference=dict(checks=len(errors), step=step,
            max_absolute_error=max(errors), absolute_tolerance=tolerance),
        direction_checks=sign_checks, exact_foreground_loss_and_derivative_checks=foreground_checks,
        invalid_positive_background_target_rejected=rejected_invalid_background,
        examples=examples, background_low_score_limits=low_score,
        at_background_p025=dict(qfl_to_bce=bg["qfl"] / bg["bce"],
            mixture_to_bce=bg["background_mixture"] / bg["bce"]),
        limits=[
            "No actual cassette output, native assignment or model gradient was measured here.",
            "Foreground logit gradients are preserved only at identical fixed logits, detached targets and native assignment mask.",
            "A background gradient can change shared parameters and future assignments, including useful detections.",
            "Evaluation misses, matches and extras do not define native training foreground/background membership.",
            "The fixed positive target optimum and positively assigned duplicate problem remain.",
            "Coefficients sum to one but do not equalize gradient magnitude or task strength.",
            "Any later comparison must keep native target-sum normalizer, gain and branch weights unchanged.",
            "This project hypothesis is not a measured recognition improvement or a method attributed to a cited paper."],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        examples_csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest())
    (args.output / "scalar-proof.json").write_text(json.dumps(proof, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({k: proof[k] for k in ("status", "independent_finite_difference",
          "exact_foreground_loss_and_derivative_checks", "at_background_p025")}))


if __name__ == "__main__":
    main()
