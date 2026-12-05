#!/usr/bin/env python3
"""Package explicitly selected original recovery evidence, without model work."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ALLOWED_SUFFIXES = (".jsonl.gz", ".jsonl", ".json", ".py", ".md", ".patch", ".diff", ".txt")
MANIFEST = "manifest.json"
CHUNK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def suffix(name):
    return next((ending for ending in ALLOWED_SUFFIXES if name.lower().endswith(ending)), None)


def selected_files(specifications):
    require(specifications, "Select at least one original file with --file NAME=PATH")
    entries, names = [], {MANIFEST}
    for specification in specifications:
        logical, separator, original = specification.partition("=")
        require(separator and logical and original, "Each --file must be NAME=PATH")
        path = PurePosixPath(logical)
        require(not path.is_absolute() and "\\" not in logical and ":" not in logical
                and "\0" not in logical and str(path) == logical
                and all(part not in {"", ".", ".."} for part in path.parts),
                "Unsafe logical name: " + logical)
        folded = logical.casefold()
        require(not any(folded == other or folded.startswith(other + "/")
                        or other.startswith(folded + "/") for other in names),
                "Duplicate, reserved or conflicting logical name: " + logical)
        source = Path(original)
        require(suffix(logical) is not None and suffix(source.name) is not None,
                "File type is not allowed: " + logical)
        require(suffix(logical) == suffix(source.name),
                "Logical and original file suffixes must agree: " + logical)
        require(source.is_file(), "Original is not a readable regular file: " + logical)
        names.add(folded)
        entries.append((logical, source))
    return sorted(entries)


def member_info(logical):
    info = ZipInfo(logical, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = ZIP_STORED if logical.lower().endswith(".gz") else ZIP_DEFLATED
    return info


def hash_stream(stream):
    checksum, size = hashlib.sha256(), 0
    for chunk in iter(lambda: stream.read(CHUNK), b""):
        checksum.update(chunk)
        size += len(chunk)
    return size, checksum.hexdigest()


def verify_package(output, manifest):
    expected = {entry["logical_name"]: entry for entry in manifest["files"]}
    with ZipFile(output) as archive:
        require(sorted(archive.namelist()) == sorted([MANIFEST, *expected]),
                "Written archive membership differs")
        require(json.loads(archive.read(MANIFEST)) == manifest, "Written manifest differs")
        for name, entry in expected.items():
            with archive.open(name) as stream:
                size, checksum = hash_stream(stream)
            require((size, checksum) == (entry["bytes"], entry["sha256"]),
                    "Written member failed byte/hash verification: " + name)


def collect(specifications, output):
    entries = selected_files(specifications)
    output = Path(output)
    require(output.suffix.lower() == ".zip", "Output must have the .zip suffix")
    manifest = {
        "schema": "training-recovery-r123-package-v1",
        "scope": "Only explicitly selected original files; byte identity is checked, execution claims are not.",
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "host_paths_recorded_by_collector": False,
        "original_file_contents": "Preserved exactly, including any paths already present in those contents.",
        "files": [],
    }
    created = False
    try:
        # Exclusive creation protects an existing output, including a dangling symlink.
        # No input is opened for writing and no directory is searched or traversed.
        with output.open("xb") as handle:
            created = True
            with ZipFile(handle, "w", allowZip64=True) as archive:
                for logical, source in entries:
                    checksum, size = hashlib.sha256(), 0
                    with source.open("rb") as incoming, archive.open(
                            member_info(logical), "w", force_zip64=True) as outgoing:
                        before = os.fstat(incoming.fileno())
                        for chunk in iter(lambda: incoming.read(CHUNK), b""):
                            outgoing.write(chunk)
                            checksum.update(chunk)
                            size += len(chunk)
                        after = os.fstat(incoming.fileno())
                    require(before.st_size == after.st_size == size and
                            before.st_mtime_ns == after.st_mtime_ns and
                            before.st_ctime_ns == after.st_ctime_ns,
                            "Original changed while being read: " + logical)
                    manifest["files"].append({
                        "logical_name": logical, "bytes": size, "sha256": checksum.hexdigest()})
                archive.writestr(member_info(MANIFEST),
                                 json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n")
        verify_package(output, manifest)
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise
    with output.open("rb") as stream:
        size, checksum = hash_stream(stream)
    return {"status": "packaged_and_verified", "archive_name": output.name,
            "bytes": size, "sha256": checksum, "original_files": len(entries)}


def self_test():
    """Software fixtures only: no model, dataset or training execution."""
    passed = []
    with tempfile.TemporaryDirectory(prefix="r123-collector-check-") as temporary:
        folder = Path(temporary)
        source = folder / "helper.py"
        trace = folder / "trace.jsonl.gz"
        originals = {
            source: b"# Original fixture bytes; this script is never executed.\nx = 47\n",
            trace: gzip.compress(b'{"fixture":true}\n', mtime=0),
        }
        for path, data in originals.items():
            path.write_bytes(data)
        specs = ["source/helper.py=" + str(source), "reference/trace.jsonl.gz=" + str(trace)]
        output = folder / "recovery.zip"
        result = collect(specs, output)
        require(result["original_files"] == 2, "Fixture inventory differs")
        with ZipFile(output) as archive:
            require(archive.read("source/helper.py") == originals[source] and
                    archive.read("reference/trace.jsonl.gz") == originals[trace],
                    "Original bytes did not survive packaging")
            manifest = json.loads(archive.read(MANIFEST))
            require(str(folder) not in json.dumps(manifest), "Collector leaked host input paths")
        require(all(path.read_bytes() == data for path, data in originals.items()),
                "Packaging changed an original file")
        passed.append("exact source/trace bytes, hashes and logical names; originals unchanged")

        def reject(name, operation):
            try:
                operation()
            except (ValueError, FileExistsError):
                passed.append(name)
            else:
                raise AssertionError("Unsafe fixture accepted: " + name)

        for name in ("../helper.py", "/helper.py", r"..\helper.py", "C:/helper.py"):
            reject("reject unsafe name " + name,
                   lambda n=name: selected_files([n + "=" + str(source)]))
        reject("reject duplicate logical name", lambda: selected_files([specs[0], specs[0]]))
        reject("reject case-insensitive duplicate", lambda: selected_files(
            [specs[0], "SOURCE/HELPER.py=" + str(source)]))
        reject("reject file/directory name conflict", lambda: selected_files(
            ["helper.py=" + str(source), "helper.py/nested.py=" + str(source)]))
        receipt = folder / "receipt.json"
        receipt.write_bytes(b"{}\n")
        reject("reserve manifest.json", lambda: selected_files(["manifest.json=" + str(receipt)]))
        disallowed = folder / "disallowed.pt"
        disallowed.write_bytes(b"Extension-check fixture, not model data.")
        reject("reject model extension even with allowed logical suffix", lambda: selected_files(
            ["source/disguised.py=" + str(disallowed)]))
        reject("reject archive input", lambda: selected_files(
            ["source/disguised.py=" + str(output)]))
        reject("reject renamed gzip trace", lambda: selected_files(["trace.txt=" + str(trace)]))
        previous = output.read_bytes()
        reject("refuse output overwrite", lambda: collect(specs, output))
        require(output.read_bytes() == previous, "Existing output was altered")
        require(all(path.read_bytes() == data for path, data in originals.items()),
                "Rejection checks changed an original file")
    return {"status": "passed", "scope": "Software packaging fixtures only",
            "cases": len(passed), "checks": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", action="append", default=[], metavar="NAME=PATH",
                        help="Explicit original file; repeat for every file to include.")
    parser.add_argument("--output", type=Path, help="New ZIP in an existing directory; never overwritten.")
    parser.add_argument("--self-test", action="store_true", help="Run bounded software packaging checks.")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        if not args.file and args.output is None:
            return
    require(args.output is not None, "--output is required when packaging evidence")
    print(json.dumps(collect(args.file, args.output)))


if __name__ == "__main__":
    main()
