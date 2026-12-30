#!/usr/bin/env python3
"""Rebuild one recorded R144 input tensor from original pixels, without a model."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROLE_SHA = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
TRACE_SHA = "beff79f059b474a4c4b872afc5b6eae3e1aa1043c5b50c69a34ae5628189b01f"
CENSUS_SHA = "23a9860eaa5dcadad1967a95a0fac8e59a570b5e0aef613b6b6fdc9414cc8a69"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(image_path, roles_path, traces_path, census_path):
    import numpy as np
    from PIL import Image

    if digest(roles_path.read_bytes()) != ROLE_SHA or digest(traces_path.read_bytes()) != TRACE_SHA:
        raise ValueError("Authenticated R144 roles or export trace bytes differ")
    encoded = image_path.read_bytes()
    roles = json.loads(roles_path.read_text())
    matches = [r for r in roles["records"] if r["image_sha256"] == digest(encoded)]
    if len(matches) != 1:
        raise ValueError("Original image must have exactly one authenticated role record")
    record = matches[0]
    if record["role"] != "heldout" or len(encoded) != record["image_bytes"]:
        raise ValueError("Original image role or byte count differs")
    if digest(census_path.read_bytes()) != CENSUS_SHA:
        raise ValueError("Authenticated R144 census bytes differ")
    census = json.loads(gzip.decompress(census_path.read_bytes()))
    counts = Counter(r["image"] for r in census["proposals"] if r["usefulness_label"] == 1)
    dominant = min(counts, key=lambda identity: (-counts[identity], identity))
    if record["id"] != dominant:
        raise ValueError("Original image is not the declared dominant residual photograph")
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        pixels = np.asarray(rgb)
        rgb_hash = digest(b"r144-decoded-rgb-v1\0" + width.to_bytes(4, "big")
                          + height.to_bytes(4, "big") + rgb.tobytes())
    if (width, height) != (1280, 720) or rgb_hash != record["decoded_rgb_sha256"]:
        raise ValueError("Decoded RGB dimensions or authenticated pixel digest differ")

    # At this fixed original size, stride-32 LetterBox requires no interpolation:
    # 720 -> 736 rows, with eight rows of value 114 above and below the image.
    padded = np.pad(pixels, ((8, 8), (0, 0), (0, 0)), constant_values=114)
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)).astype("<f4")[None]
    tensor /= np.float32(255)
    traces = json.loads(traces_path.read_text())
    trace = [r for r in traces if r["image_id"] == record["id"]]
    if len(trace) != 1:
        raise ValueError("Export trace must contain the photograph exactly once")
    tensor_hash = digest(tensor.tobytes())
    if tensor_hash != trace[0]["input_tensor_sha256"]:
        raise ValueError("Reconstructed FP32 RGB input differs from the exported input")
    return {
        "schema": "r145-original-input-reconstruction-v1", "passed": True,
        "selection": "Post hoc original photograph with the largest useful-residual count.",
        "image_sha256": digest(encoded), "image_bytes": len(encoded),
        "decoded_rgb_sha256": rgb_hash, "input_tensor_sha256": tensor_hash,
        "roles_sha256": digest(roles_path.read_bytes()),
        "traces_sha256": digest(traces_path.read_bytes()),
        "census_sha256": digest(census_path.read_bytes()),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "original_width_height": [width, height], "tensor_shape": list(tensor.shape),
        "padding_top_bottom": [8, 8], "padding_value": 114,
        "resize_interpolation": False, "model_imports": 0, "model_forwards": 0,
        "numpy_version": np.__version__,
        "interpretation": "Checks recorded image identity, decoding, channel order, padding and FP32 normalization. Does not rerun the detector or establish why its scores are low.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.image, args.roles, args.traces, args.census)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": result["passed"], "model_forwards": 0}))


if __name__ == "__main__":
    main()
