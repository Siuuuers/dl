#!/usr/bin/env python3
"""Independent R81 source, image arithmetic, scoring-adapter and notebook review.

Does not load a checkpoint or perform detector inference.  Uses an independently
constructed separable Gaussian to check the filter mathematics and then checks
byte-identical quantized outputs against the focused producer receipt.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def byte_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def rename_keys(value):
    if isinstance(value, dict):
        return {("identity" if k == "1.0" else k): rename_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rename_keys(v) for v in value]
    return value


def independent_context(value):
    x = np.arange(-96, 97, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2 * 32. * 32.))
    kernel /= kernel.sum()
    horizontal = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"),
                                    1, np.pad(value, ((0, 0), (96, 96)), mode="reflect"))
    return np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="valid"),
                               0, np.pad(horizontal, ((96, 96), (0, 0)), mode="reflect"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--prepared-work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, prepared = args.repo.resolve(), args.prepared_work.resolve()
    evidence = repo / "docs/thesis/evidence/spatial-value-probe-r81"
    focused_path = evidence / "prepublication-validation.json"
    focused = json.loads(focused_path.read_text())
    assert focused["status"] == "passed" and focused["fresh_inference"] is False and focused["training"] is False
    for relative, expected in focused["source_files_sha256"].items():
        assert sha(repo / relative) == expected, relative
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "scripts"))
    driver = importlib.import_module("run_spatial_value_probe_r81")
    builder = importlib.import_module("build_spatial_value_probe_r81_notebook")
    old = importlib.import_module("run_intensity_probe_r78")
    protocol = json.loads((evidence / "protocol.json").read_text())
    assert driver.protocol() == protocol
    assert protocol["transform"]["annotation_access"] is False
    assert protocol["parameters"] == {
        "alpha": .5, "gaussian_sigma_x_px": 32., "gaussian_sigma_y_px": 32.,
        "gaussian_kernel": [193, 193], "gaussian_border": "BORDER_REFLECT_101",
        "mask_low": .25, "mask_high": .75, "mask": "u=clip((0.75-L)/0.5,0,1); m=3*u**2-2*u**3"}
    for key in ("inference", "scoring", "references", "identity_tolerances", "identity_gate",
                "inference_calls", "packages", "inference_source_sha256"):
        assert protocol[key] == old.protocol()[key], key
    assert "does not isolate spatial placement from strength" in protocol["interpretation"]
    inherited = json.loads((repo / driver.INHERITED_SOURCE_PATH).read_text())
    assert sha(repo / driver.INHERITED_SOURCE_PATH) == driver.INHERITED_SOURCE_SHA
    for relative, expected in inherited["files_sha256"].items():
        assert sha(repo / relative) == expected
    closure = driver.source_files(repo)
    assert closure == focused["source_files_sha256"]

    # This syntactic guard supplements the human review of the complete function.
    tree = ast.parse((repo / "scripts/run_spatial_value_probe_r81.py").read_text())
    transform = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "transform")
    assert [a.arg for a in transform.args.args] == ["image", "treatment"]
    names = {n.id for n in ast.walk(transform) if isinstance(n, ast.Name)}
    assert not names & {"references", "labels", "predictions", "boxes", "keypoints", "ROOT", "work", "open", "read", "Path"}
    forbidden_calls = {n.func.id for n in ast.walk(transform) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert forbidden_calls <= {"isinstance", "min", "max", "float", "int", "len", "need", "digest", "distribution"}

    original_inventory = json.loads((repo / "docs/thesis/evidence/size-brightness-r78/inputs.json").read_text())
    pixel_receipts = focused["checks"]["all_twenty_verified_photos_range_endpoints_gain_and_geometry"]["pixel_receipts"]
    assert set(pixel_receipts) == {row["image"] for row in original_inventory["images"]}
    photo_checks, max_context_error = {}, 0.
    for row in original_inventory["images"]:
        path = prepared / "images" / (row["image"] + ".png")
        assert sha(path) == row["sha256"]
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        image = np.ascontiguousarray(rgb[:, :, ::-1])
        assert image.shape == (720, 1280, 3)
        normalized = image.astype(np.float64) / 255.
        value = normalized.max(axis=2)
        independent = independent_context(value)
        opencv = cv2.GaussianBlur(value, (193, 193), sigmaX=32., sigmaY=32., borderType=cv2.BORDER_REFLECT_101)
        error = float(np.max(np.abs(independent - opencv)))
        assert error < 3e-15, (row["image"], error)
        max_context_error = max(max_context_error, error)
        u = np.maximum(0., np.minimum(1., (.75 - independent) / .5))
        local_mask = 3. * u ** 2 - 2. * u ** 3
        local_gain = 1. + .5 * local_mask * (1. - value)
        global_gain = 1. + .5 * (1. - value)
        global_continuous = 255. * global_gain[:, :, None] * normalized
        local_continuous = 255. * local_gain[:, :, None] * normalized
        assert global_continuous.min() >= 0. and global_continuous.max() <= 255.
        assert local_continuous.min() >= 0. and local_continuous.max() <= 255.
        transformed = {"identity": image.copy(),
                       "global_curve": np.rint(global_continuous).astype(np.uint8),
                       "local_curve": np.rint(local_continuous).astype(np.uint8)}
        assert np.all(image <= transformed["local_curve"]) and np.all(transformed["local_curve"] <= transformed["global_curve"])
        photo_checks[row["image"]] = {"original_sha256": row["sha256"], "maximum_context_abs_difference": error,
                                      "independent_pixel_hashes": {}}
        for treatment, result in transformed.items():
            digest = byte_sha(result)
            assert digest == pixel_receipts[row["image"]][treatment]["pixel_sha256"], (row["image"], treatment)
            assert np.array_equal(result[value == 0.], image[value == 0.])
            assert np.array_equal(result[value == 1.], image[value == 1.])
            photo_checks[row["image"]]["independent_pixel_hashes"][treatment] = digest
        print("Independent pixels:", row["image"], flush=True)

    inputs = old.load_inputs(old.prepared_inputs(prepared))
    key = next(iter(inputs["expected"]))
    baseline = inputs["expected"][key]
    fixture_new = {name: baseline for name in ("identity", "global_curve", "local_curve")}
    fixture_old = {"1.0": baseline, "global_curve": baseline, "local_curve": baseline}
    expected_result, expected_details = old.measure(inputs["references"], fixture_old)
    expected_result = rename_keys(expected_result)
    expected_details = rename_keys(expected_details)
    expected_result["baseline_arm"] = "identity"
    actual_result, actual_details = driver.measure(inputs["references"], fixture_new)
    assert expected_result == actual_result and expected_details == actual_details
    assert old.protocol()["identity_tolerances"] == protocol["identity_tolerances"]
    independent_controls = [[checkpoint, "identity", view, image] for checkpoint in inputs["expected"]
                            for image in sorted(r["id"] for r in inputs["images"]) for view in ("original", "reflected")]
    independent_treatments = [[checkpoint, treatment, view, image] for checkpoint in inputs["expected"]
                             for treatment in ("global_curve", "local_curve")
                             for image in sorted(r["id"] for r in inputs["images"]) for view in ("original", "reflected")]
    assert len(independent_controls) == 160 and len(independent_treatments) == 320
    assert driver.expected_calls(inputs, False) == independent_controls
    assert driver.expected_calls(inputs, True) == independent_controls + independent_treatments

    notebook = builder.build("0" * 40, sha(repo / "scripts/run_spatial_value_probe_r81.py"))
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(code) == 4
    for index, content in enumerate(code):
        compile(content, f"independent-r81-cell-{index+1}", "exec")
    assert 'run(command("prepare"))' in code[1]
    assert 'run(command("run", "--device", DEVICE))' in code[2]
    assert 'run(command("verify"))' in code[3]
    materialized = {path for path in closure if path.startswith("scripts/")}
    materialized.update({driver.PROTOCOL_PATH, driver.INHERITED_SOURCE_PATH, old.PROTOCOL_PATH})
    assert set(closure) <= materialized
    assert all("/" + relative in code[0] for relative in (driver.PROTOCOL_PATH, driver.INHERITED_SOURCE_PATH, old.PROTOCOL_PATH))
    assert '"/scripts/"' in code[0]
    for name, wanted in protocol["packages"].items():
        assert importlib.metadata.version(name) == wanted, name
    result = {
        "schema": "spatial-value-probe-r81-independent-source-validation-v1", "status": "passed",
        "verifier_sha256": sha(__file__), "driver_sha256": sha(repo / "scripts/run_spatial_value_probe_r81.py"),
        "protocol_sha256": sha(evidence / "protocol.json"), "focused_validation_sha256": sha(focused_path),
        "source_files_sha256": closure,
        "checks": {
            "all_inherited_sources_unchanged": {"status": "passed", "files": len(inherited["files_sha256"])},
            "no_reference_or_prediction_access_in_transform": "passed, source review and syntactic guard",
            "all_twenty_independent_gaussian_and_quantized_pixel_checks": "passed",
            "shared_channel_gain_black_and_highlight_endpoints_no_clipping": "passed",
            "unchanged_legacy_measurement_under_explicit_key_adapter": "passed on cached identical-prediction fixture, no treatment inference",
            "independent_control_and_treatment_call_plan": {"controls": 160, "treatments_after_pass_only": 320},
            "four_notebook_cells_compile_and_sparse_source_closure": {"status": "passed", "files": len(closure), "actual_execution": False},
            "global_local_strength_confound_recorded": True},
        "maximum_independent_gaussian_absolute_difference": max_context_error,
        "images": photo_checks, "model_forwards": 0, "checkpoint_loads": 0, "optimizer_updates": 0,
        "limitations": "Source and arithmetic review only. Notebook construction used a syntactic dummy pin and was not executed. Actual notebook execution and fresh checkpoint identity gates require a published source checkout. No filter performance or treatment inference is claimed."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": "passed", "images": len(photo_checks), "maximum_context_error": max_context_error,
                      "source_files": len(closure), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
