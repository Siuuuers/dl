#!/usr/bin/env python3
"""Recover the pinned PR175 evidence with verified public files and no model load.

The output directory must be new or empty. A supplied parts directory is read
only. Missing parts are downloaded into the output directory. Model checkpoints
are reconstructed only with --include-models, and are never deserialized.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import urllib.request
import zipfile


RETURN_COMMIT = "7cff91176c761a871b3221ce5bd8f9057505a14a"
BASE_URL = (
    "https://raw.githubusercontent.com/Siuuuers/dl/"
    + RETURN_COMMIT
    + "/results/t4/baomai-optimizer-observer-r98-t4-001/"
)
MANIFEST_FILE = "return-manifest.json"
MANIFEST_BYTES = 15539
MANIFEST_SHA256 = "a671f1822d4211e5c8b1936ce1beb5e7a20a650d2b50b20bff238d6ec8f94b21"
MAX_EXPANDED_BYTES = 1024 ** 3
MAX_ARCHIVE_MEMBERS = 10000
CHUNK_BYTES = 1024 ** 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
            value.update(block)
    return value.hexdigest()


def verify_file(path, size, expected_sha):
    require(not path.is_symlink() and path.is_file(), f"Not a regular file: {path.name}")
    require(path.stat().st_size == size, f"Wrong file size: {path.name}")
    require(digest(path) == expected_sha, f"SHA256 mismatch: {path.name}")


def safe_relative_path(name):
    parts = name.rstrip("/").split("/")
    require(
        bool(name) and not name.startswith("/") and "\\" not in name
        and "\x00" not in name and all(p not in ("", ".", "..") for p in parts)
        and ":" not in parts[0],
        "Unsafe archive path",
    )
    return PurePosixPath(*parts)


def regular_zip_entry(info):
    kind = stat.S_IFMT(info.external_attr >> 16)
    expected = stat.S_IFDIR if info.is_dir() else stat.S_IFREG
    require(kind in (0, expected), "Archive contains a symlink or special file")
    require(not (info.flag_bits & 1), "Encrypted archive entries are unsupported")


def download(name, destination, size, expected_sha):
    require(safe_relative_path(name).name == name, "Download name must be a basename")
    request = urllib.request.Request(BASE_URL + name, headers={"User-Agent": "cassette-return-recovery"})
    count = 0
    with urllib.request.urlopen(request, timeout=45) as source, destination.open("xb") as target:
        for block in iter(lambda: source.read(CHUNK_BYTES), b""):
            count += len(block)
            require(count <= size, f"Download exceeds pinned size: {name}")
            target.write(block)
    verify_file(destination, size, expected_sha)


def recover_manifest(output, cache):
    cached = cache / MANIFEST_FILE if cache else None
    target = output / MANIFEST_FILE
    if cached is not None and (cached.exists() or cached.is_symlink()):
        verify_file(cached, MANIFEST_BYTES, MANIFEST_SHA256)
        with target.open("xb") as stream:
            stream.write(cached.read_bytes())
        source = "cache"
    else:
        download(MANIFEST_FILE, target, MANIFEST_BYTES, MANIFEST_SHA256)
        source = "download"
    manifest = json.loads(target.read_text())
    require(manifest["schema"] == "optimizer-observer-r98-return-v1", "Unexpected manifest schema")
    require(manifest["status"] == "completed", "Return is not marked completed")
    return manifest, source


def recover_parts(parts, output, cache):
    result, records = {}, []
    for index, part in enumerate(parts, 1):
        name = part["file"]
        require(safe_relative_path(name).name == name, "Part name must be a basename")
        require(name not in result, "Duplicate part filename")
        cached = cache / name if cache else None
        if cached is not None and (cached.exists() or cached.is_symlink()):
            verify_file(cached, part["bytes"], part["sha256"])
            path, source = cached, "cache"
        else:
            local_parts = output / "parts"
            local_parts.mkdir(exist_ok=True)
            path, source = local_parts / name, "download"
            download(name, path, part["bytes"], part["sha256"])
        result[name] = path
        records.append({"file": name, "bytes": part["bytes"], "sha256": part["sha256"], "source": source})
        if index % 5 == 0 or index == len(parts):
            print(f"Verified {index}/{len(parts)} wrapped parts", flush=True)
    return result, records


def assemble(parts, files, target, expected_size, expected_sha):
    # The verified manifest fixes list order; model parts have no index field.
    with target.open("xb") as destination:
        for part in parts:
            with zipfile.ZipFile(files[part["file"]]) as archive:
                entries = archive.infolist()
                require(len(entries) == 1 and entries[0].filename == part["member"], "Unexpected wrapper members")
                info = entries[0]
                safe_relative_path(info.filename)
                regular_zip_entry(info)
                require(not info.is_dir() and info.file_size == part["member_bytes"], "Wrong member size")
                value, count = hashlib.sha256(), 0
                with archive.open(info) as source:
                    for block in iter(lambda: source.read(CHUNK_BYTES), b""):
                        count += len(block)
                        require(count <= part["member_bytes"], "Member exceeds pinned size")
                        value.update(block)
                        destination.write(block)
                require(count == part["member_bytes"] and value.hexdigest() == part["member_sha256"], "Member hash mismatch")
    verify_file(target, expected_size, expected_sha)
    return {"file": target.name, "bytes": expected_size, "sha256": expected_sha}


def extract_evidence(path, output):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        require(len(entries) <= MAX_ARCHIVE_MEMBERS, "Too many archive entries")
        expanded = sum(info.file_size for info in entries)
        require(expanded <= MAX_EXPANDED_BYTES, "Archive exceeds expanded-size bound")
        names = {}
        for info in entries:
            name = safe_relative_path(info.filename)
            regular_zip_entry(info)
            require(name not in names, "Duplicate archive path")
            names[name] = info.is_dir()
        for name in names:
            require(all(names.get(parent, True) for parent in name.parents), "Conflicting file/directory paths")
        output.mkdir()
        written = 0
        for info in entries:
            target = output.joinpath(*safe_relative_path(info.filename).parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            count = 0
            with archive.open(info) as source, target.open("xb") as destination:
                for block in iter(lambda: source.read(CHUNK_BYTES), b""):
                    count += len(block)
                    require(count <= info.file_size, "Expanded member exceeds recorded size")
                    destination.write(block)
            require(count == info.file_size, "Incomplete extracted member")
            written += count
    require(written == expanded, "Expanded byte count differs")
    return len(entries), written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or empty recovery directory")
    parser.add_argument("--parts-dir", type=Path, help="Read-only cache of wrapped parts and optionally return-manifest.json")
    parser.add_argument("--include-models", action="store_true", help="Also reconstruct both checkpoint files without loading them")
    args = parser.parse_args()
    requested_output = args.output.expanduser()
    require(not requested_output.is_symlink(), "Output directory must not be a symlink")
    output = requested_output.resolve()
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Output directory must be new or empty")
    cache = args.parts_dir.expanduser().resolve() if args.parts_dir else None
    require(cache is None or cache.is_dir(), "Parts cache does not exist")
    output.mkdir(parents=True, exist_ok=True)
    manifest, manifest_source = recover_manifest(output, cache)
    evidence = manifest["evidence"]
    jobs = [(evidence["parts"], evidence["file"], evidence["bytes"], evidence["sha256"])]
    if args.include_models:
        for role in ("reference", "candidate"):
            model = manifest["models"][role]
            jobs.append((model["parts"], model["model_file"], model["model_bytes"], model["model_sha256"]))
    all_parts = [part for parts, _, _, _ in jobs for part in parts]
    files, wrappers = recover_parts(all_parts, output, cache)
    assembled = []
    for parts, name, size, expected_sha in jobs:
        require(safe_relative_path(name).name == name, "Output filename must be a basename")
        assembled.append(assemble(parts, files, output / name, size, expected_sha))
    count, expanded = extract_evidence(output / evidence["file"], output / "return")
    receipt = {
        "schema": "optimizer-return-recovery-helper-r100-v1",
        "status": "passed", "return_commit": RETURN_COMMIT,
        "helper_sha256": digest(Path(__file__)),
        "manifest": {"file": MANIFEST_FILE, "bytes": MANIFEST_BYTES, "sha256": MANIFEST_SHA256, "source": manifest_source},
        "include_models": args.include_models, "wrapper_count": len(wrappers), "wrappers": wrappers,
        "verified_all_wrapper_member_hashes": True, "assembled": assembled,
        "archive_members": count, "extracted_bytes": expanded,
        "expanded_size_limit_bytes": MAX_EXPANDED_BYTES, "extracted_directory": "return",
        "model_deserializations": 0,
    }
    with (output / "recovery-validation.json").open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    print(f"Recovered {count} evidence members ({expanded:,} bytes); models included: {args.include_models}")


if __name__ == "__main__":
    main()
