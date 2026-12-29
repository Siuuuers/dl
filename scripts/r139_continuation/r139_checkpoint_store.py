"""Private R139 archive publication and recovery; training artifacts are never modified."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid
import zipfile

PARTS = ("state.pt", "consumed-batches.jsonl", "fit/results.csv",
         "fit/weights/last.pt", "fit/weights/best.pt")
ATTEMPT = re.compile(r"epoch-(\d{4})-([a-f0-9]{32})\Z")

def need(ok, message):
    if not ok:
        raise RuntimeError(message)

def encoded(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()

def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def flush(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

def validate_progress(progress, budget):
    epoch = len(progress["epochs"])
    n, images = epoch * budget["batches_per_epoch"], epoch * (budget["images"] // 200)
    steps = [i for i in budget["optimizer_batch_indices"] if i < n]
    need(1 <= epoch < 200 and progress["epochs"] == list(range(1, epoch + 1))
         and (progress["batches"], progress["images"], progress["steps"]) == (n, images, len(steps))
         and progress["optimizer_batch_indices"] == steps, "Invalid committed epoch/batch/optimizer boundary")
    return epoch

def validate_trace(path, progress, budget):
    n, images, private = 0, 0, None
    with path.open("rb") as f:
        for line in f:
            need(line.endswith(b"\n"), "Uncommitted trace tail")
            row = json.loads(line)
            need(row["batch_index"] == n and row["epoch"] == n // budget["batches_per_epoch"] + 1,
                 "Trace batch cursor differs")
            need(len(row["image_ids"]) == len(row["augmentation_trace"]), "Trace image count differs")
            for ident, audit in zip(row["image_ids"], row["augmentation_trace"], strict=True):
                need(audit["image_index"] == images and audit["image_id"] == ident, "Trace image cursor differs")
                event, = audit["albumentations"]
                if private is not None:
                    need(event["before"] == private, "Trace augmentation state discontinuity")
                private = event["after"]
                images += 1
            n += 1
    need((n, images) == (progress["batches"], progress["images"]), "Uncommitted or incomplete trace")
    return private

def verify_attempt(folder, identity):
    marker = json.loads((folder / "ready.json").read_bytes())
    need(marker["schema"] == 1, "Unexpected recovery schema")
    need(marker["identity"] == identity, "Recovery identity differs; will not train on another recipe/runtime")
    archive = folder / "epoch.zip"
    need(archive.stat().st_size == marker["bytes"] and filehash(archive) == marker["sha256"],
         "Drive archive missing or incomplete")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        need(sorted(names) == sorted((*PARTS, "progress.json")), "Unexpected recovery archive paths")
    return archive

def publish(storage, out, identity, state, progress):
    import torch
    epoch = state["epoch"]
    storage.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".r139-local-", dir=out.parent) as tmp:
        tmp = Path(tmp)
        local = tmp / "epoch.zip"
        torch.save(state, tmp / "state.pt")
        with zipfile.ZipFile(local, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            z.write(tmp / "state.pt", "state.pt")
            for n in PARTS[1:]:
                z.write(out / n, n)
            z.writestr("progress.json", encoded(progress))
        digest, size = filehash(local), local.stat().st_size
        destination = storage / f"epoch-{epoch:04d}-{uuid.uuid4().hex}"
        destination.mkdir()
        with local.open("rb") as src, (destination / "epoch.zip").open("xb") as dest:
            shutil.copyfileobj(src, dest, 2**20)
            dest.flush()
            os.fsync(dest.fileno())
        need(filehash(destination / "epoch.zip") == digest, "Drive checkpoint readback disagreed")
        flush(destination / "ready.json", encoded(dict(schema=1, identity=identity, bytes=size, sha256=digest)))
        need(json.loads((destination / "ready.json").read_bytes())["sha256"] == digest,
             "Checkpoint marker readback disagreed")
    print("Verified R139 Drive recovery checkpoint:", destination.name, "bytes:", size, flush=True)
    return destination

def select(storage, identity, epoch=None):
    if not storage.exists():
        return None
    folders = [p for p in storage.iterdir() if p.is_dir() and (m := ATTEMPT.fullmatch(p.name))
               and (epoch is None or int(m[1]) == epoch)]
    incomplete = []
    for folder in sorted(folders, reverse=True):
        if not (folder / "ready.json").is_file():
            incomplete.append(folder.name)
            continue
        # A committed but damaged or incompatible checkpoint is not silently skipped.
        return verify_attempt(folder, identity)
    if incomplete:
        print("No published checkpoint at the requested boundary; incomplete copies preserved:", incomplete, flush=True)
    return None

def load(archive, out, budget, *, defer_fit=False):
    import torch
    with zipfile.ZipFile(archive) as z:
        progress = json.loads(z.read("progress.json"))
        epoch = validate_progress(progress, budget)
        need(int(ATTEMPT.fullmatch(archive.parent.name)[1]) == epoch, "Archive epoch differs")
        for name in PARTS:
            target = out / (name.replace("fit/", ".r139-pending-fit/", 1)
                            if defer_fit and name.startswith("fit/") else name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, target.open("xb") as dest:
                shutil.copyfileobj(src, dest)
    statefile = out / "state.pt"
    state = torch.load(statefile, map_location="cpu", weights_only=True)
    statefile.unlink()
    need(state["epoch"] == epoch and state["last_step"] == progress["optimizer_batch_indices"][-1],
         "State epoch/optimizer cursor differs")
    need(validate_trace(out / PARTS[1], progress, budget) == state["observer_private"],
         "Saved observer cursor disagrees with committed trace")
    fit = out / (".r139-pending-fit" if defer_fit else "fit")
    with (fit / "results.csv").open(newline="") as f:
        need([int(r["epoch"]) for r in csv.DictReader(f)] == progress["epochs"], "Results CSV boundary differs")
    return state, progress

def materialize_fit(out, native_path):
    """Install checkpoint outputs after Ultralytics selects its original fit path."""
    fit = out / "fit"
    pending = out / ".r139-pending-fit"
    need(fit.resolve() == native_path.resolve(), "Native continuation output path changed")
    for name in PARTS:
        if name.startswith("fit/"):
            need(not (out / name).exists(), "Native continuation would overwrite a fit artifact")
    for name in PARTS:
        if name.startswith("fit/"):
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with (pending / Path(name).relative_to("fit")).open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    shutil.rmtree(pending)

def retain_latest(storage, identity, count):
    """Only prune this helper's ready snapshots after a newly verified copy."""
    if count is None:
        return
    candidates = sorted((p for p in storage.iterdir() if ATTEMPT.fullmatch(p.name)
                         and p.is_dir() and not p.is_symlink() and (p / "ready.json").is_file()),
                        reverse=True)
    # Keep the newest two physical copies only when both can be verified.
    if len(candidates) <= count:
        return
    for p in candidates[:count]:
        verify_attempt(p, identity)
    for p in candidates[count:]:
        marker = json.loads((p / "ready.json").read_bytes())
        if marker.get("identity") == identity and {x.name for x in p.iterdir()} == {"ready.json", "epoch.zip"}:
            (p / "ready.json").unlink()  # interrupted cleanup remains unambiguously uncommitted
            (p / "epoch.zip").unlink()
            p.rmdir()
