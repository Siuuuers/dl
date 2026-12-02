#!/usr/bin/env python3
"""Recover hash-pinned original development PNGs for the R111 review."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import urllib.request

from PIL import Image

COMMIT = "7f5de034884588d1a64e3a407cc83bcf477fe02b"
RECEIPT = "docs/thesis/evidence/failure-properties-r109/image-recovery.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError("The recovery receipt already exists; retain it.")
    source_bytes = (args.repo / RECEIPT).read_bytes()
    historical = json.loads(source_bytes)
    args.output.mkdir(parents=True, exist_ok=True)

    def recover(item):
        name, expected = item
        relative = expected["source_repository_path"]
        if relative != "data/images/val/" + name + ".png":
            raise ValueError("Unexpected source path")
        url = "https://media.githubusercontent.com/media/Siuuuers/dl/" + COMMIT + "/" + relative
        target = args.output / (name + ".png")
        reused = target.exists()
        if reused:
            data = target.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=45) as response:
                data = response.read()
        if len(data) != expected["encoded_bytes"] or sha(data) != expected["encoded_sha256"]:
            raise ValueError("Original PNG byte identity mismatch: " + name)
        with Image.open(io.BytesIO(data)) as im:
            if im.format != "PNG" or im.mode != "RGB" or im.size != (1280, 720):
                raise ValueError("Image format mismatch: " + name)
            rgb = sha(im.tobytes())
        if rgb != expected["decoded_rgb_sha256"]:
            raise ValueError("Original decoded RGB identity mismatch: " + name)
        if not reused:
            target.write_bytes(data)
        return name, {"source_url": url, "encoded_bytes": len(data),
                      "encoded_sha256": sha(data), "decoded_rgb_sha256": rgb,
                      "width": 1280, "height": 720, "mode": "RGB", "reused": reused}

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = dict(pool.map(recover, historical["records"].items()))
    receipt = {"schema": "r111-original-image-recovery-v1", "status": "passed",
               "source_commit": COMMIT, "historical_receipt": RECEIPT,
               "historical_receipt_sha256": sha(source_bytes),
               "recovery_script_sha256": sha(Path(__file__).read_bytes()),
               "image_count": len(records), "records": records,
               "image_transforms": 0, "model_calls": 0}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "passed", "images": len(records), "output": str(args.output)}))


if __name__ == "__main__":
    main()
