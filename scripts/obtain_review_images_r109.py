#!/usr/bin/env python3
"""Recover the exact R102/R104 development PNGs, without model execution.

The R108 repository commit fixes the reference manifest and original image LFS
identities. Existing verified source bytes are preferred; optional LFS fetching
is limited to the required validation photographs. Rendered PDFs and annotated
previews are never used as image inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

import PIL
from PIL import Image

SOURCE_COMMIT = "104d840d9e4226427e66b4c0a22fa64d915df1c9"
REFERENCE_MANIFEST = "data/reviews/fronts-2026-12-01-r102/manifest.json"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git_bytes(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def main(args):
    repo, ret, out = args.repo.resolve(), args.return_root.resolve(), args.output.resolve()
    receipt_path = args.receipt.resolve() if args.receipt else out.parent / "image-recovery.json"
    manifest_bytes = git_bytes(repo, "show", SOURCE_COMMIT + ":" + REFERENCE_MANIFEST)
    manifest = json.loads(manifest_bytes)
    returned_reference = (ret / "references/r102/manifest.json").read_bytes()
    require(returned_reference == manifest_bytes, "Returned R102 manifest differs from the pinned repository")
    source_bytes = (ret / "inputs/source-manifest.json").read_bytes()
    source_manifest = json.loads(source_bytes)
    source_rows = {row["id"]: row for row in source_manifest["records"]}
    names = sorted(manifest["files"])
    require(len(names) == 20 and manifest["expected_counts"]["fronts"] == 658,
            "Unexpected development cohort")
    lfs_root = Path(git_bytes(repo, "rev-parse", "--git-path", "lfs/objects").decode().strip())
    if not lfs_root.is_absolute():
        lfs_root = repo / lfs_root
    roots = [p.resolve() for p in args.cache_root] + [repo / "data/images/val"]
    specs = {}
    for name in names:
        require(re.fullmatch(r"new_\d{6}", name) is not None, "Unexpected image identifier")
        ref = manifest["files"][name]
        source = source_rows[name]
        require(source["split"] == "val" and source["original_size"] == [1280, 720],
                "Original image dimensions/split differ")
        require(source["image_sha256"] == ref["image_sha256"], "Image identity differs between manifests")
        relative = "data/images/val/" + name + ".png"
        pointer = git_bytes(repo, "show", SOURCE_COMMIT + ":" + relative)
        match = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n", pointer)
        require(match is not None, "Expected a pinned original-image LFS pointer")
        oid, size = match[1].decode(), int(match[2])
        require(oid == ref["image_sha256"], "LFS object differs from the frozen image identity")
        specs[name] = {"path": relative, "sha256": oid, "bytes": size,
                       "lfs_pointer_sha256": digest(pointer),
                       "lfs_object": lfs_root / oid[:2] / oid[2:4] / oid}

    def locate(name):
        spec = specs[name]
        choices = [out / (name + ".png")] + [p / (name + ".png") for p in roots] + [spec["lfs_object"]]
        for path in choices:
            if path.is_file() and path.stat().st_size == spec["bytes"]:
                data = path.read_bytes()
                if digest(data) == spec["sha256"]:
                    return path, data
        return None

    missing = [name for name in names if locate(name) is None]
    lfs_fetch_invocations = 0
    if missing:
        require(args.fetch_lfs, "Original images unavailable; pass verified --cache-root or --fetch-lfs: " + ", ".join(missing))
        subprocess.run(["git", "-C", str(repo), "lfs", "fetch", "--include=" + ",".join(specs[n]["path"] for n in missing),
                        "--exclude=", "origin", SOURCE_COMMIT], check=True)
        lfs_fetch_invocations += 1
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    copied = reused = 0
    for name in names:
        found = locate(name)
        require(found is not None, "Original bytes still unavailable: " + name)
        path, data = found
        spec = specs[name]
        with Image.open(io.BytesIO(data)) as image:
            require(image.format == "PNG" and image.size == (1280, 720) and image.mode == "RGB",
                    "Expected original 1280x720 RGB PNG: " + name)
            image.load()
            pixels = image.tobytes()
        target = out / (name + ".png")
        if target.exists():
            require(target.read_bytes() == data, "Existing output differs and will not be replaced: " + name)
            reused += 1
        else:
            target.write_bytes(data)
            copied += 1
        require(target.stat().st_size == spec["bytes"] and digest(target.read_bytes()) == spec["sha256"],
                "Materialized image verification failed: " + name)
        records[name] = {"file": name + ".png", "source_repository_path": spec["path"],
                         "source_lfs_pointer_sha256": spec["lfs_pointer_sha256"],
                         "encoded_sha256": spec["sha256"], "encoded_bytes": spec["bytes"],
                         "decoded_rgb_sha256": digest(pixels), "decoded_rgb_bytes": len(pixels),
                         "width": 1280, "height": 720, "mode": "RGB",
                         "verified_cache_source": str(path), "materialized_path": str(target)}
    receipt = {"schema": "r109-original-image-recovery-v1", "status": "passed",
               "source_repository": "Siuuuers/dl", "source_commit": SOURCE_COMMIT,
               "reference_manifest": REFERENCE_MANIFEST, "reference_manifest_sha256": digest(manifest_bytes),
               "r104_source_manifest_sha256": digest(source_bytes), "script_sha256": digest(Path(__file__).read_bytes()),
               "image_count": len(records), "total_encoded_bytes": sum(r["encoded_bytes"] for r in records.values()),
               "decoded_rgb_hash_definition": "SHA-256 of Pillow RGB image.tobytes(), row-major 8-bit R,G,B, width=1280,height=720; no gamma/ICC, geometric, contrast or annotation transform applied.",
               "pillow_version": PIL.__version__, "copied_images": copied, "reused_images": reused,
               "lfs_fetch_invocations": lfs_fetch_invocations, "records": records,
               "model_loads": 0, "model_forwards": 0, "annotation_changes": 0,
               "limits": ["These are the exact encoded development PNGs in the supplied dataset, not sensor-raw acquisitions.",
                          "Exposure, lighting calibration, depth, camera response and scene independence are not established by image-byte identity.",
                          "Decoded hashes bind a defined RGB array; original PNG bytes remain authoritative."]}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    require(not receipt_path.exists(), "Existing recovery receipt will not be overwritten")
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "passed", "images": len(records), "copied": copied, "reused": reused,
                      "encoded_bytes": receipt["total_encoded_bytes"], "output": str(out), "receipt": str(receipt_path)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--return-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, action="append", default=[])
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--fetch-lfs", action="store_true")
    main(parser.parse_args())
