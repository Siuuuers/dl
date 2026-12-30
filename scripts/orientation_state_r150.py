"""Authenticated FP32 epoch-boundary state for the ordinary R150 F-only loader.

Native half-precision EMA exports are never used for optimization continuation.
The pinned R139 generic RNG/loader primitives are reused without its slot sampler.
Exact continuation remains conditional on an executed same-runtime fork proof.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
HELPERS = ROOT / "scripts/r139_continuation"
if str(HELPERS) not in sys.path:
    sys.path.insert(0, str(HELPERS))
import r139_exact_state as exact


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    write(temporary, encoded(value))
    temporary.replace(path)


def state_digests(state):
    import torch

    def digest_value(value):
        h = hashlib.sha256()

        def token(text):
            raw = text.encode()
            h.update(len(raw).to_bytes(8, "big"))
            h.update(raw)

        def walk(item):
            token("Tensor" if isinstance(item, torch.Tensor) else type(item).__name__)
            if isinstance(item, torch.Tensor):
                tensor = item.detach().cpu().contiguous()
                token(str(tensor.dtype))
                token(repr(tuple(tensor.shape)))
                h.update(tensor.reshape(-1).view(torch.uint8).numpy())
            elif isinstance(item, dict):
                token(str(len(item)))
                for key in sorted(item, key=lambda k: (type(k).__name__, str(k))):
                    walk(key)
                    walk(item[key])
            elif isinstance(item, (list, tuple)):
                token(str(len(item)))
                for child in item:
                    walk(child)
            elif item is None or type(item) in (str, int, float, bool):
                token(repr(item))
            else:
                raise TypeError("Unsupported exact-state type: " + str(type(item)))

        walk(value)
        return h.hexdigest()

    return {key: digest_value(value) for key, value in state.items()}


def restore(trainer, state):
    """Restore ordinary-loader state; no fixed-slot sampler is imported or used."""
    trainer.model.load_state_dict(state["model"], strict=True)
    trainer.ema.ema.load_state_dict(state["ema"], strict=True)
    trainer.ema.updates = state["ema_updates"]
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.scheduler.load_state_dict(state["scheduler"])
    trainer.scaler.load_state_dict(state["scaler"])
    for name, parameter in trainer.model.named_parameters():
        parameter.grad = state["grads"][name].to(parameter) if name in state["grads"] else None
    for name in exact.FIELDS:
        setattr(trainer, name, state["fields"][name])
    for name, value in state["stopper"].items():
        setattr(trainer.stopper, name, value)
    for name, value in state["criterion"].items():
        setattr(trainer.model.criterion, name, value)
    trainer.start_epoch = state["epoch"]
    for loader, saved in zip((trainer.train_loader, trainer.test_loader), state["loaders"], strict=True):
        exact.restore_loader(loader, saved)
    exact.rng_write(trainer, state["rng"])
    current = exact.capture(trainer, state["last_step"], committed_epoch=state["epoch"])
    need(state_digests(current) == state_digests(state), "Restored FP32 boundary differs")
    return state["last_step"]


PARTS = ("state.pt", "consumed-batches.jsonl", "fit/results.csv", "fit/weights/last.pt", "fit/args.yaml")


def verify_checkpoint(folder, identity=None):
    folder = Path(folder)
    need(folder.is_dir() and not folder.is_symlink(), "Invalid recovery directory")
    marker = json.loads((folder / "ready.json").read_bytes())
    need(marker["schema"] == "orientation-training-r150-exact-boundary-v1", "Recovery schema differs")
    if identity is not None:
        need(marker["identity"] == identity, "Recovery source/data/recipe/runtime/gates differ")
    need(set(marker["files"]) == {*PARTS, "progress.json"}, "Recovery inventory differs")
    for name, item in marker["files"].items():
        path = folder / name
        need(path.is_file() and not path.is_symlink() and path.stat().st_size == item["bytes"]
             and sha(path) == item["sha256"], "Recovery bytes differ: " + name)
    return marker


def publish(storage, out, identity, state, progress, *, retain=2):
    """Publish only after readback; retain previous ready states until the new one verifies."""
    import torch
    storage, out = Path(storage), Path(out)
    storage.mkdir(parents=True, exist_ok=True)
    epoch = state["epoch"]
    need(1 <= epoch <= 35 and (retain is None or retain >= 1), "Invalid R150 recovery boundary/retention")
    previous = []
    for path in storage.glob("epoch-*-*"):
        if (path / "ready.json").is_file():
            prior = verify_checkpoint(path)
            need(prior["identity"] == identity, "Recovery storage contains another execution identity")
            previous.append((prior["epoch"], path))
    need(not previous or epoch >= max(row[0] for row in previous), "A newer committed boundary already exists")
    destination = storage / f"epoch-{epoch:04d}-{uuid.uuid4().hex}"
    destination.mkdir()
    state_path = destination / "state.pt"
    with state_path.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    for name in PARTS[1:]:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with (out / name).open("rb") as source, target.open("xb") as stream:
            shutil.copyfileobj(source, stream, 2**20)
            stream.flush()
            os.fsync(stream.fileno())
        need(sha(target) == sha(out / name), "Recovery copy readback differs: " + name)
    write(destination / "progress.json", encoded(progress))
    files = {name: {"bytes": (destination / name).stat().st_size, "sha256": sha(destination / name)}
             for name in (*PARTS, "progress.json")}
    # Reload with the restricted tensor/data unpickler before declaring recoverability.
    reloaded = torch.load(state_path, map_location="cpu", weights_only=True)
    digests = state_digests(state)
    need(state_digests(reloaded) == digests, "FP32 recovery serialization differs")
    del reloaded
    marker = {"schema": "orientation-training-r150-exact-boundary-v1", "identity": identity,
              "epoch": epoch, "state_components_sha256": digests, "files": files,
              "native_fp16_checkpoint_used_for_resume": False}
    write(destination / "ready.json", encoded(marker))
    verify_checkpoint(destination, identity)
    # Only this identity's fully committed generations are eligible for retention.
    if retain is not None:
        candidates = []
        for path in storage.glob("epoch-*-*"):
            if path.is_dir() and not path.is_symlink() and (path / "ready.json").is_file():
                value = json.loads((path / "ready.json").read_bytes())
                if value.get("identity") == identity:
                    candidates.append((value["epoch"], path))
        candidates.sort(key=lambda row: (row[0], row[1].name), reverse=True)
        kept, epochs_kept = {destination}, {epoch}
        for candidate_epoch, path in candidates:
            if len(kept) < retain and candidate_epoch not in epochs_kept:
                kept.add(path)
                epochs_kept.add(candidate_epoch)
        for path in kept:
            verify_checkpoint(path, identity)
        for _, path in candidates:
            if path not in kept:
                verify_checkpoint(path, identity)
                shutil.rmtree(path)
    atomic_json(storage / "latest.json", {"directory": destination.name,
                "ready_sha256": sha(destination / "ready.json"), "epoch": epoch})
    return destination, marker


def load(folder, identity, out):
    """Authenticate all bytes before loading tensor/data state; preserve original files."""
    import torch
    folder, out = Path(folder), Path(out)
    marker = verify_checkpoint(folder, identity)
    progress = json.loads((folder / "progress.json").read_bytes())
    state = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
    need(state["epoch"] == marker["epoch"] == len(progress["epochs"])
         and state["last_step"] == progress["optimizer_batch_indices"][-1], "Recovery cursor differs")
    need(state_digests(state) == marker["state_components_sha256"], "Recovery components differ")
    write(out / "consumed-batches.jsonl", (folder / "consumed-batches.jsonl").read_bytes())
    return state, progress, marker


def restore_native_artifacts(folder, out):
    """Called after native setup has selected fit/ and removed any old CSV."""
    for name in ("fit/results.csv", "fit/weights/last.pt"):
        write(Path(out) / name, (Path(folder) / name).read_bytes())


def select_checkpoint(storage, *, maximum_epoch=34):
    """Select a verified committed boundary; damaged ready generations fail closed."""
    storage = Path(storage)
    if not storage.exists():
        return None
    eligible = []
    for folder in storage.glob("epoch-*-*"):
        if (folder / "ready.json").is_file():
            marker = verify_checkpoint(folder)
            if 1 <= marker["epoch"] <= maximum_epoch:
                eligible.append((marker["epoch"], folder.name, folder))
    pointer = storage / "latest.json"
    if pointer.is_file() and eligible:
        latest = json.loads(pointer.read_bytes())
        need(Path(latest["directory"]).name == latest["directory"], "Unsafe recovery pointer")
        folder = storage / latest["directory"]
        marker = verify_checkpoint(folder)
        need(sha(folder / "ready.json") == latest["ready_sha256"] and marker["epoch"] == latest["epoch"], "Recovery pointer differs")
        if marker["epoch"] == max(row[0] for row in eligible):
            return folder
    return max(eligible)[2] if eligible else None


def verify_completed(folder):
    folder = Path(folder)
    marker = json.loads((folder / "ready.json").read_bytes())
    need(marker["schema"] == "orientation-training-r150-completed-v1", "Completed archive schema differs")
    expected = {"receipt.json", "consumed-batches.jsonl", "fit/results.csv", "fit/weights/last.pt", "fit/args.yaml"}
    need(set(marker["files"]) == expected, "Completed archive inventory differs")
    for name, checksum in marker["files"].items():
        path = folder / name
        need(path.is_file() and not path.is_symlink() and sha(path) == checksum,
             "Completed archive bytes differ: " + name)
    receipt = json.loads((folder / "receipt.json").read_bytes())
    need(receipt["schema"] == "orientation-training-r150-training-v1" and receipt["status"] == "complete"
         and receipt["mode"] == "train" and receipt["epochs"] == list(range(1, 36)),
         "Completed archive is not the measured fixed35 run")
    need(receipt["source_sha256"] == marker["source_sha256"]
         and receipt["staging_sha256"] == marker["staging_sha256"], "Completed archive binding differs")
    for name, checksum in receipt["artifacts"].items():
        need(marker["files"][name] == checksum, "Completed receipt artifact differs")
    return marker


def persist_completed(storage, out):
    storage, out = Path(storage), Path(out)
    final = storage / "completed"
    if final.exists():
        marker = verify_completed(final)
        need(marker["files"]["receipt.json"] == sha(out / "receipt.json"), "Existing completed run differs")
        return final
    temporary = storage / ("completed.tmp-" + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    names = ("receipt.json", "consumed-batches.jsonl", "fit/results.csv", "fit/weights/last.pt", "fit/args.yaml")
    for name in names:
        write(temporary / name, (out / name).read_bytes())
        need(sha(temporary / name) == sha(out / name), "Completed artifact readback differs")
    receipt = json.loads((out / "receipt.json").read_bytes())
    marker = {"schema": "orientation-training-r150-completed-v1", "source_sha256": receipt["source_sha256"],
              "staging_sha256": receipt["staging_sha256"], "files": {name: sha(temporary / name) for name in names}}
    write(temporary / "ready.json", encoded(marker))
    verify_completed(temporary)
    temporary.replace(final)
    return final


def restore_completed(storage, out):
    """Restore immutable final artifacts; caller must verify_run against current staging."""
    folder, out = Path(storage) / "completed", Path(out)
    marker = verify_completed(folder)
    need(not out.exists(), "Existing run preserved; restore completed artifacts to a fresh run name")
    out.mkdir(parents=True)
    for name in marker["files"]:
        write(out / name, (folder / name).read_bytes())
    return out
