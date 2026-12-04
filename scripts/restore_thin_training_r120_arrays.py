#!/usr/bin/env python3
"""Restore the exact large R120 NPZ containers from hash-bound byte parts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def local_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path is outside its artifact directory: {relative}")
    return path


def verify(path: Path, record: dict) -> None:
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Missing or incorrect file size: {path}")
    if sha256(path) != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parents[1] / "docs/thesis/evidence/thin-training-r120")
    parser.add_argument("--output-root", type=Path, help="Alternate directory for the restored arrays/ paths.")
    parser.add_argument("--check", action="store_true", help="Verify parts and existing NPZ files without writing.")
    args = parser.parse_args()
    root = args.evidence.resolve()
    output = (args.output_root or root).resolve()
    manifest_path = root / "archive-storage.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema"] != "r120-lossless-byte-parts-v1":
        raise ValueError("Unsupported archive storage schema")
    created = 0
    part_count = 0
    for record in manifest["files"]:
        parts = [local_path(root, part["path"]) for part in record["parts"]]
        for path, part in zip(parts, record["parts"]):
            verify(path, part)
            part_count += 1
        target = local_path(output, record["path"])
        if target.exists() or args.check:
            verify(target, record)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix="r120-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                for path in parts:
                    with path.open("rb") as source:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            stream.write(block)
            verify(temporary, record)
            if target.exists():
                verify(target, record)
            else:
                temporary.rename(target)
                created += 1
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print(json.dumps({"status": "passed", "archives_verified": len(manifest["files"]), "parts_verified": part_count,
                      "archives_created": created, "archive_storage_sha256": sha256(manifest_path),
                      "script_sha256": sha256(Path(__file__)), "model_calls": 0}, indent=2))


if __name__ == "__main__":
    main()
