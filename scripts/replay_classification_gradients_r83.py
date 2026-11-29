#!/usr/bin/env python3
"""Replay fixed classification objectives from the older R74 cached logits.

No checkpoint is loaded and no detector forward, optimizer update, or model-
parameter backward pass occurs. Targets and foreground ownership stay frozen.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np


ARCHIVE_SHA = "25d109b853718a17c94131d66bb0254b4d2a790e7ab483a608c43c5a58aa206a"
CHECKPOINT_SHA = "c749fcff2126467cbc770f75a71fd79da51ebd08308ba909a448c3dd8cb5b372"
OBJECTIVES = ("native_bce", "qfl_beta2", "varifocal_a075_g2")
PROTOCOL = {
    "schema": "classification-gradients-r83-protocol-v1",
    "status": "exploratory_cached_reanalysis_locally_frozen_before_outcomes_not_GitHub_preregistered",
    "archive_sha256": ARCHIVE_SHA,
    "checkpoint_sha256": CHECKPOINT_SHA,
    "source": "Completed R74 PR158 reviewed-label checkpoint snapshot; not the later R76/R77 four-checkpoint cohort",
    "scope": {"training_images": 137, "development_images": 20, "branches": ["one2many", "one2one"],
              "branch_image_records": 314, "target_records": 8884, "anchors_per_image_branch": 19320,
              "new_image_forwards": 0, "optimizer_updates": 0, "model_parameter_backwards": 0},
    "reconstruction": "Use every cached class logit. All foreground anchors are cached. Fill q=0, foreground=False, owner=-1 only outside cached anchor IDs; verify full foreground counts against archived images.json. Audit foreground q=0 and background q>0 separately.",
    "precision": "Analytic objective/gradient values use float64 converted from stored float32 logits and targets. Sigmoid is recomputed from the logit, not copied from rounded stored p. Native float32 BCE and denominator are independently replayed against archived records.",
    "normalization": "For each original single-image branch use archived D=max(sum(native q),1) and native class gain c=0.5. Preserve original D for all objectives, without renormalizing by modulated weights. Report c/D-scaled quantities and raw numerators.",
    "detachment": "q, foreground ownership and D are constants. Differentiate sigmoid-dependent QFL and negative varifocal weights. No gradient through assignment, q or D.",
    "native_bce": "C(z,q)=softplus(z)-q*z; dC/dz=p-q, p=sigmoid(z).",
    "qfl_beta2": "C*(p-q)^2; derivative=(p-q)*((p-q)^2+2*p*(1-p)*C). Same modulation as completed quality_focal_r61.py.",
    "varifocal_a075_g2": "For q>0: q*C, derivative=q*(p-q). For q=0: 0.75*p^2*C(z,0), derivative=0.75*(p^3+2*p^2*(1-p)*C(z,0)). The mathematical q>0 branch is not silently replaced by fg_mask.",
    "strata": ["all", "foreground", "unassigned", "positive_q", "zero_q", "foreground_zero_q", "unassigned_positive_q", "known_0", "known_1", "known_2"],
    "directions": ["all", "below_target_p_lt_q", "equal_target_p_eq_q", "above_target_p_gt_q"],
    "aggregation": "Record image/stratum/direction counts, loss numerator, gain-normalized loss, signed logit-gradient sum, L1 mass, increase-score and decrease-score mass, L2 norm. Then sum within split and branch, retaining per-image distributions and per-target records. Strata overlap and are not additive categories.",
    "branch_weights": {"applied_in_main_results": {"one2many": 1.0, "one2one": 1.0},
                       "native_schedule_context": {"initial": {"one2many": 0.8, "one2one": 0.2}, "final": {"one2many": 0.1, "one2one": 0.9}},
                       "constant_schedule_context": {"one2many": 0.8, "one2one": 0.2},
                       "interpretation": "Factors recorded separately; no sum across heads or reconstruction of actual stochastic training is claimed."},
    "cases": "Replay all 81 previously frozen R74 case roles, including all 50 unmatched outputs. Retain actual owner/target, descriptive reference, and score-gradient sign. Repeated roles for the same anchor remain explicit.",
    "empty_images": "Keep reference-empty images, D=1 and all negative terms, without special-case exclusion.",
    "verification": {"autograd": "Independent PyTorch float64 BCE implementation on fixed synthetic grid and deterministic sampled real logits; target and normalizer detached.",
                     "autograd_atol": 1e-12, "autograd_rtol": 1e-10,
                     "archived_fp32_BCE_atol": 2e-5, "archived_fp32_BCE_rtol": 2e-6,
                     "archived_fp32_normalizer_atol": 2e-4, "archived_fp32_normalizer_rtol": 2e-6},
    "interpretation": "Conditional logit derivatives describe local score pressure at fixed assignments, not parameter-gradient cancellation, optimization history, recognition improvement, calibration or evidence about the later four checkpoints. No threshold or coefficient search.",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = encoded(value)
    if path.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    need(not path.exists() or path.read_bytes() == payload, "Existing output differs: " + str(path))
    path.write_bytes(payload)


def freeze(output):
    save(output / "protocol.json", PROTOCOL)
    receipt = output / "protocol-freeze.json"
    if not receipt.exists():
        save(receipt, {"created_utc": datetime.now(timezone.utc).isoformat(),
                       "protocol_sha256": digest(encoded(PROTOCOL)),
                       "script_sha256": digest(Path(__file__).read_bytes()),
                       "outcomes_present_at_freeze": (output / "summary.json").exists(),
                       "registration": "Local freeze before this exploratory replay; not a prior GitHub preregistration"})
    print("Frozen exploratory protocol: " + str(output / "protocol.json"), flush=True)


def terms(z, q):
    p = np.exp(-np.logaddexp(0.0, -z))
    c = np.logaddexp(0.0, -z) * q + np.logaddexp(0.0, z) * (1.0-q)
    d = p-q
    losses = {"native_bce": c, "qfl_beta2": c*d*d,
              "varifocal_a075_g2": np.where(q > 0, q*c, .75*p*p*c)}
    gradients = {"native_bce": d, "qfl_beta2": d*(d*d+2*p*(1-p)*c),
                 "varifocal_a075_g2": np.where(q > 0, q*d, .75*(p**3+2*p*p*(1-p)*c))}
    return p, losses, gradients


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {"count": len(a), "min": float(a.min()) if len(a) else None,
            "median": float(np.median(a)) if len(a) else None,
            "mean": float(a.mean()) if len(a) else None,
            "max": float(a.max()) if len(a) else None}


def metric(loss, gradient, mask, scale):
    l, g = loss[mask], gradient[mask]
    return {"count": int(mask.sum()), "loss_numerator": float(l.sum()),
            "normalized_loss": float(l.sum()*scale),
            "gradient_signed_sum": float(g.sum()*scale),
            "gradient_l1_mass": float(np.abs(g).sum()*scale),
            "increase_score_mass": float(-g[g < 0].sum()*scale),
            "decrease_score_mass": float(g[g > 0].sum()*scale),
            "gradient_l2_squared": float(np.dot(g, g)*scale*scale)}


def masks(fg, q, owner_known):
    return {"all": np.ones(len(q), dtype=bool), "foreground": fg, "unassigned": ~fg,
            "positive_q": q > 0, "zero_q": q == 0,
            "foreground_zero_q": fg & (q == 0), "unassigned_positive_q": ~fg & (q > 0),
            **{f"known_{k}": fg & (owner_known == k) for k in range(3)}}


def verify_autograd(samples):
    import torch
    import torch.nn.functional as F
    z_grid, q_grid = np.meshgrid(np.array([-50., -20., -5., -1., 0., 1., 5., 20., 50.]),
                               np.array([0., 1e-8, .01, .25, .5, .75, .99, 1.]))
    equal_q = np.array([.01, .25, .5, .75, .99])
    z = np.concatenate([z_grid.ravel(), np.log(equal_q/(1-equal_q)), np.array([v[0] for v in samples])])
    q = np.concatenate([q_grid.ravel(), equal_q, np.array([v[1] for v in samples])])
    _, analytic_l, analytic_g = terms(z, q)
    records = {}
    for name in OBJECTIVES:
        leaf = torch.tensor(z, dtype=torch.float64, requires_grad=True)
        target = torch.tensor(q, dtype=torch.float64)
        prob = leaf.sigmoid()
        base = F.binary_cross_entropy_with_logits(leaf, target, reduction="none")
        value = base if name == "native_bce" else base*(prob-target).abs().pow(2) if name == "qfl_beta2" else torch.where(target > 0, target*base, .75*prob.pow(2)*base)
        gradient, = torch.autograd.grad(value.sum(), leaf)
        actual_l, actual_g = value.detach().numpy(), gradient.numpy()
        need(np.allclose(actual_l, analytic_l[name], rtol=1e-10, atol=1e-12), name+" independent loss check failed")
        need(np.allclose(actual_g, analytic_g[name], rtol=1e-10, atol=1e-12), name+" independent gradient check failed")
        records[name] = {"max_loss_absolute_difference": float(np.abs(actual_l-analytic_l[name]).max()),
                         "max_gradient_absolute_difference": float(np.abs(actual_g-analytic_g[name]).max())}
    # Explicitly distinguish full derivative from treating the negative weight as detached.
    neg = q == 0
    p = np.exp(-np.logaddexp(0.0, -z))
    extra = analytic_g["varifocal_a075_g2"][neg] - .75*p[neg]**3
    need(bool((extra > 0).any()), "Differentiable negative-weight term absent")
    return {"status": "passed", "torch_version": torch.__version__, "synthetic_and_real_points": len(z),
            "real_points": len(samples), "objectives": records,
            "negative_weight_derivative_present": True, "atol": 1e-12, "rtol": 1e-10,
            "target_requires_grad": False, "model_loaded": False}


def run(archive, output):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    need((output / "protocol.json").read_bytes() == encoded(PROTOCOL), "Freeze the exact local protocol first")
    receipt = json.loads((output / "protocol-freeze.json").read_bytes())
    need(receipt["script_sha256"] == digest(Path(__file__).read_bytes()) and not receipt["outcomes_present_at_freeze"], "Script changed after local freeze or freeze was retrospective")
    payload = archive.read_bytes()
    need(digest(payload) == ARCHIVE_SHA, "Archived R74 bytes differ")
    rows, targets, cases, empty_images, sampled = [], [], [], [], []
    aggregate = defaultdict(list)
    audits, fp32_deltas = [], []
    with ZipFile(io.BytesIO(payload)) as source:
        old_protocol = json.loads(source.read("protocol.json"))
        need(old_protocol["checkpoint_sha256"] == CHECKPOINT_SHA, "Wrong older checkpoint")
        observations = json.loads(source.read("images.json"))
        old_cases = json.loads(gzip.decompress(source.read("case-anchors.json.gz")))
        case_lookup = defaultdict(list)
        for case in old_cases:
            case_lookup[case["split"], case["image_id"], "one2many"].append(case)
        input_hashes = {name: digest(source.read(name)) for name in ("protocol.json", "images.json", "case-anchors.json.gz", "assignment-primitives.npz")}
        with np.load(io.BytesIO(source.read("assignment-primitives.npz")), allow_pickle=False) as data:
            for obs in observations:
                split, image, branch = obs["split"], obs["image_id"], obs["branch"]
                prefix = f"{split}/{image}/{branch}/"
                ids = data[prefix+"anchor_indices"]
                z32 = data[prefix+"all_class_logits"]
                z = z32.astype(np.float64)
                q32 = np.zeros_like(z32)
                q32[ids] = data[prefix+"q"]
                q = q32.astype(np.float64)
                fg = np.zeros(len(z), dtype=bool)
                fg[ids] = data[prefix+"foreground"]
                owners = np.full(len(z), -1, dtype=np.int64)
                owners[ids[fg[ids]]] = data[prefix+"owner_indices"][fg[ids]]
                gt_known = (data[prefix+"gt_points"][..., 2] > 0).sum(-1)
                known = np.full(len(z), -1, dtype=np.int64)
                known[fg] = gt_known[owners[fg]]
                need(len(z) == 19320 and len(ids) == len(np.unique(ids)), "Wrong raw scope or repeated cached ID")
                need(int(fg.sum()) == obs["native_foreground"], "Foreground cache incomplete")
                need(np.isfinite(z).all() and np.isfinite(q).all() and ((q >= 0) & (q <= 1)).all(), "Nonfinite logits or invalid target")
                D, gain = float(obs["normalizer"]), float(obs["native_class_gain"])
                need(gain == .5, "Changed native class gain")
                native_D = float(torch.from_numpy(q32).sum().clamp(min=1))
                native_C = float(F.binary_cross_entropy_with_logits(torch.from_numpy(z32), torch.from_numpy(q32), reduction="sum"))
                need(np.isclose(native_D, D, rtol=2e-6, atol=2e-4), "Archived native target denominator not reproduced")
                need(np.isclose(native_C, obs["class_BCE_sum"], rtol=2e-6, atol=2e-5), "Archived native BCE not reproduced")
                fp32_deltas.append({"split": split, "image_id": image, "branch": branch,
                                    "normalizer_abs_difference": abs(native_D-D),
                                    "BCE_sum_abs_difference": abs(native_C-obs["class_BCE_sum"])})
                p, losses, gradients = terms(z, q)
                need(np.allclose(p[ids], data[prefix+"p"], rtol=3e-6, atol=1e-7), "Cached probability/logit disagreement")
                scale = gain/D
                audit = {"split": split, "image_id": image, "branch": branch, "anchors": len(z),
                         "cached_anchors": len(ids), "foreground": int(fg.sum()), "positive_q": int((q > 0).sum()),
                         "foreground_zero_q": int((fg & (q == 0)).sum()), "unassigned_positive_q": int((~fg & (q > 0)).sum()),
                         "targets": len(gt_known), "normalizer": D, "native_class_gain": gain,
                         "branch_multiplier_applied": 1.0, "input_tensor_sha256": obs["input_tensor_sha256"]}
                audits.append(audit)
                if not len(gt_known):
                    need(D == 1 and not fg.any() and not q.any(), "Reference-empty image contract differs")
                    empty_images.append({**audit, "objectives": {name: metric(losses[name], gradients[name], np.ones(len(z), dtype=bool), scale) for name in OBJECTIVES}})
                directions = {"all": np.ones(len(z), dtype=bool), "below_target_p_lt_q": p < q,
                              "equal_target_p_eq_q": p == q, "above_target_p_gt_q": p > q}
                strata = masks(fg, q, known)
                for group, mask in strata.items():
                    for direction, condition in directions.items():
                        chosen = mask & condition
                        result = {name: metric(losses[name], gradients[name], chosen, scale) for name in OBJECTIVES}
                        row = {"split": split, "image_id": image, "branch": branch, "stratum": group,
                               "direction": direction, "count": int(chosen.sum()), "normalizer": D,
                               "p": stats(p[chosen]), "q": stats(q[chosen]), "objectives": result}
                        rows.append(row)
                        aggregate[split, branch, group, direction].append(row)
                for gi, k in enumerate(gt_known):
                    selected = fg & (owners == gi)
                    by_direction = {direction: {name: metric(losses[name], gradients[name], selected & mask, scale) for name in OBJECTIVES}
                                    for direction, mask in directions.items()}
                    targets.append({"split": split, "image_id": image, "branch": branch,
                                    "target_id": f"{image}/R{gi+1:03d}", "known_corners": int(k),
                                    "assigned_anchors": np.flatnonzero(selected).tolist(), "foreground_zero_q": int((selected & (q == 0)).sum()),
                                    "p": stats(p[selected]), "q": stats(q[selected]), "directions": by_direction})
                for case in case_lookup[split, image, branch]:
                    index = case["anchor_index"]
                    need(float(z32[index]) == case["logit"] and float(q32[index]) == case["q"] and bool(fg[index]) == case["foreground"], "Case anchor identity differs")
                    select = np.zeros(len(z), dtype=bool); select[index] = True
                    cases.append({**case, "recomputed_probability_float64": float(p[index]),
                                  "objectives": {name: metric(losses[name], gradients[name], select, scale) for name in OBJECTIVES}})
                chosen = set(np.linspace(0, len(z)-1, 17, dtype=int).tolist())
                for mask in strata.values():
                    ix = np.flatnonzero(mask)
                    if len(ix):
                        chosen.update([int(ix[0]), int(ix[-1]), int(ix[np.argmax(p[ix])]), int(ix[np.argmin(p[ix])])])
                sampled.extend((float(z[i]), float(q[i])) for i in sorted(chosen))
    need(len(observations) == 314 and len(targets) == 8884 and len(cases) == 81, "Scope mismatch")
    need(sum(a["foreground"] for a in audits if a["branch"] == "one2many") == 44086, "Primary foreground inventory differs")
    validation = verify_autograd(sampled)
    validation.update({"input_archive_sha256": ARCHIVE_SHA, "input_members_sha256": input_hashes,
                       "archived_float32_replay": {"observations": len(fp32_deltas),
                           "max_normalizer_abs_difference": max(r["normalizer_abs_difference"] for r in fp32_deltas),
                           "max_BCE_sum_abs_difference": max(r["BCE_sum_abs_difference"] for r in fp32_deltas)},
                       "foreground_q_audit": {k: sum(r[k] for r in audits) for k in ("foreground", "positive_q", "foreground_zero_q", "unassigned_positive_q")},
                       "image_forwards": 0, "optimizer_updates": 0, "model_parameter_backwards": 0,
                       "script_sha256": digest(Path(__file__).read_bytes()), "protocol_sha256": digest(encoded(PROTOCOL))})
    groups = []
    for key, values in sorted(aggregate.items()):
        result = {}
        for name in OBJECTIVES:
            totals = {field: sum(r["objectives"][name][field] for r in values) for field in values[0]["objectives"][name]}
            totals["gradient_l2"] = float(np.sqrt(totals["gradient_l2_squared"]))
            result[name] = {"totals": totals,
                            "per_image": {field: stats([r["objectives"][name][field] for r in values])
                                          for field in ("normalized_loss", "gradient_l1_mass", "increase_score_mass", "decrease_score_mass")}}
        groups.append(dict(zip(("split", "branch", "stratum", "direction"), key), images=len(values), objectives=result))
    summary = {"schema": "classification-gradients-r83-v1", "completed": True, "protocol": PROTOCOL,
               "input_archive_sha256": ARCHIVE_SHA, "older_checkpoint_sha256": CHECKPOINT_SHA,
               "counts": {"image_branch_observations": len(observations), "target_records": len(targets),
                          "case_roles": len(cases), "empty_image_branch_observations": len(empty_images),
                          "raw_logit_records": sum(a["anchors"] for a in audits)},
               "foreground_q_audit": validation["foreground_q_audit"], "groups": groups,
               "limitations": PROTOCOL["interpretation"],
               "runtime": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "threads": 1}}
    for name, value in (("summary.json", summary), ("image-strata.json.gz", rows), ("targets.json.gz", targets),
                        ("cases.json.gz", cases), ("empty-images.json", empty_images), ("image-audits.json", audits),
                        ("native-replay.json", fp32_deltas), ("independent-autograd-validation.json", validation)):
        save(output / name, value)
    print(json.dumps({"completed": True, "image_branch_observations": len(observations), "raw_logit_records": summary["counts"]["raw_logit_records"],
                      "new_image_forwards": 0, "foreground_q_audit": validation["foreground_q_audit"],
                      "autograd": validation["status"], "output": str(output)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.output)
    else:
        need(args.archive is not None, "--archive is required for replay")
        run(args.archive, args.output)


if __name__ == "__main__":
    main()
