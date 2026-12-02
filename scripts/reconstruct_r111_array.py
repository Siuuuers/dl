#!/usr/bin/env python3
"""Restore the unchanged R111 array from its two published transport parts."""

import argparse
import hashlib
import json
from pathlib import Path


def verify(data, record):
    if len(data) != record["bytes"]:
        raise ValueError(f"Byte length mismatch: {record['name']}")
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {record['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest["format"] != "concatenated-binary-parts-v1":
        raise ValueError("Unsupported array-parts manifest")
    parts = []
    for record in manifest["parts"]:
        if Path(record["name"]).name != record["name"]:
            raise ValueError("Part name must be a filename")
        data = (args.manifest.parent / record["name"]).read_bytes()
        verify(data, record)
        parts.append(data)
    original = manifest["original"]
    if Path(original["name"]).name != original["name"]:
        raise ValueError("Output name must be a filename")
    data = b"".join(parts)
    verify(data, original)
    destination = args.output_directory or args.manifest.parent
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / original["name"]
    if output.exists():
        verify(output.read_bytes(), original)
        print(f"Already present and verified: {output}")
    else:
        with output.open("xb") as handle:
            handle.write(data)
        print(f"Reconstructed and verified: {output}")


if __name__ == "__main__":
    main()
