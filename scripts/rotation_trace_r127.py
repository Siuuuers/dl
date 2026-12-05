"""Observe the pinned R127 augmentation pipeline without drawing or resetting RNGs.

Only the fresh, workers=0, nonspatial default-Albumentations pipeline is supported.
The trace observes native module-local RNG calls, and the actual Compose call after
Ultralytics' seed guard. It does not implement transforms, replay them, restore a
checkpoint, or claim that different rotation treatments have identical pixels.
Imports and the pair comparator use only the Python standard library.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import random
import sys
from collections import deque


NATIVE_COMMIT = "ee00414e1d86e111ab17fe2aa12a29452eb4b55d"
NATIVE_SHA256 = "802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3"
ALBU_SOURCE_SHA256 = {
    "composition.py": "6c0265a1c8930de8bf68cc4a05857fa8781d3d0fca573e6a2b2b36ed24790592",
    "transforms_interface.py": "8027dab6aa3f7d2364188e7d90aeb004c6606476477fa669f36b8f9188e20167",
}
ALBU_LEAVES = (
    ("Blur", 0.01), ("MedianBlur", 0.01), ("ToGray", 0.01), ("CLAHE", 0.01),
    ("RandomBrightnessContrast", 0.0), ("RandomGamma", 0.0), ("ImageCompression", 0.0),
)
SCHEMA = "rotation-augmentation-image-r127-v1"
_INSTALLED = None


class TraceError(RuntimeError):
    """The trace no longer establishes the declared augmentation comparison."""


def need(condition, message):
    if not condition:
        raise TraceError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _freeze(value):
    """Encode observations, including actual small ndarray parameters, without RNG calls."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        need(math.isfinite(value), "Nonfinite trace value")
        return value
    if isinstance(value, (tuple, list)):
        return [_freeze(v) for v in value]
    if isinstance(value, dict):
        need(all(isinstance(k, str) for k in value), "Non-string trace dictionary key")
        return {k: _freeze(v) for k, v in value.items()}
    if hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "tolist"):
        return {"array_dtype": str(value.dtype), "shape": list(value.shape), "values": _freeze(value.tolist())}
    if hasattr(value, "item"):
        return _freeze(value.item())
    raise TraceError("Unsupported observed parameter type: " + type(value).__qualname__)


def _array(value):
    if value is None:
        return None
    need(hasattr(value, "tobytes") and hasattr(value, "shape") and hasattr(value, "dtype"),
         "Expected an actual array at the augmentation input")
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest()}


def _source_labels(labels):
    inst = labels["instances"]
    return {"cls": _array(labels["cls"]), "boxes": _array(inst.bboxes),
            "segments": _array(inst.segments), "keypoints": _array(inst.keypoints),
            "normalized": bool(inst.normalized), "bbox_format": inst._bboxes.format}


def _global_state(py_rng, np_rng):
    return {"python_sha256": _sha(_freeze(py_rng.getstate())),
            "numpy_sha256": _sha(_freeze(np_rng.get_state()))}


def _private_state(compose):
    """Hash generator positions and preserve the observable sharing relationships."""
    nodes = [compose, *compose.transforms]
    aliases, cached, result = {}, {}, []
    for index, node in enumerate(nodes):
        entry = {"path": "compose" if index == 0 else "transform/" + str(index - 1),
                 "type": type(node).__name__, "seed": _freeze(node.seed)}
        for name in ("py_random", "random_generator"):
            generator = getattr(node, name)
            identity = id(generator)
            if identity not in aliases:
                aliases[identity] = "generator/" + str(len(aliases))
                state = generator.getstate() if name == "py_random" else generator.bit_generator.state
                cached[identity] = _sha(_freeze(state))
            entry[name] = {"alias": aliases[identity], "type": type(generator).__name__,
                           "state_sha256": cached[identity]}
            if name == "random_generator":
                entry[name]["bit_generator"] = type(generator.bit_generator).__name__
        result.append(entry)
    return result


def _expected_draws():
    # Call sites in the complete, SHA-verified native source, not approximate reimplementations.
    return [
        ("python", "uniform", "Mosaic", "__call__", 340, None, [0, 1]),
        ("python", "uniform", "RandomPerspective", "_compute_affine_matrix", 1150, None, [0.0, 0.0]),
        ("python", "uniform", "RandomPerspective", "_compute_affine_matrix", 1151, None, [0.0, 0.0]),
        ("python", "uniform", "RandomPerspective", "_compute_affine_matrix", 1155, None, None),
        ("python", "uniform", "RandomPerspective", "_compute_affine_matrix", 1159, None, [1 - .15, 1 + .15]),
        ("python", "uniform", "RandomPerspective", "_compute_affine_matrix", 1164, None, [0.0, 0.0]),
        ("python", "uniform", "RandomPerspective", "_compute_affine_matrix", 1165, None, [0.0, 0.0]),
        ("python", "uniform", "RandomPerspective", "_compute_affine_matrix", 1170, None, [.5 - .05, .5 + .05]),
        ("python", "uniform", "RandomPerspective", "_compute_affine_matrix", 1171, None, [.5 - .05, .5 + .05]),
        ("python", "uniform", "MixUp", "__call__", 340, None, [0, 1]),
        ("python", "uniform", "CutMix", "__call__", 340, None, [0, 1]),
        ("python", "random", "Albumentations", "__call__", 2234, None, []),
        ("numpy", "uniform", "RandomHSV", "apply_image", 1517, None, [-1, 1, 3]),
        ("python", "random", "RandomFlip", "get_params", 1588, "vertical", []),
        ("python", "random", "RandomFlip", "get_params", 1588, "horizontal", []),
        ("python", "uniform", "Format", "_format_img", 2520, None, [0, 1]),
    ]


_DRAW_KEYS = {"domain", "method", "owner", "function", "line", "direction", "args", "kwargs", "value"}
_ROW_KEYS = {"schema", "image_index", "image_id", "source_image", "source_labels_sha256",
             "global_before", "global_after", "native_draws", "albumentations"}


def _hash_text(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_row(row, degrees):
    need(isinstance(row, dict) and set(row) == _ROW_KEYS and row["schema"] == SCHEMA, "Malformed image trace")
    need(type(row["image_index"]) is int and row["image_index"] >= 0 and
         isinstance(row["image_id"], str) and row["image_id"], "Malformed image trace identity")
    need(_hash_text(row["source_labels_sha256"]), "Missing source-label binding")
    image = row["source_image"]
    need(isinstance(image, dict) and set(image) == {"shape", "dtype", "sha256"} and
         _hash_text(image["sha256"]) and len(image["shape"]) == 3 and image["shape"][2] == 3 and
         image["dtype"] == "uint8", "Unexpected source image")
    for key in ("global_before", "global_after"):
        need(set(row[key]) == {"python_sha256", "numpy_sha256"} and
             all(_hash_text(v) for v in row[key].values()), "Malformed global RNG boundary")
    expected = _expected_draws()
    need(len(row["native_draws"]) == len(expected), "Native RNG call count changed")
    for draw, (domain, method, owner, function, line, direction, args) in zip(row["native_draws"], expected):
        need(set(draw) == _DRAW_KEYS, "Malformed native RNG observation")
        need([draw[k] for k in ("domain", "method", "owner", "function", "line", "direction")] ==
             [domain, method, owner, function, line, direction] and draw["kwargs"] == {}, "Native RNG call profile changed")
        if line == 1155:
            need(draw["args"] == [-degrees, degrees], "Wrong declared rotation interval")
            value = draw["value"]
            need(type(value) in (float, int) and math.isfinite(value) and -degrees <= value <= degrees,
                 "Invalid realized rotation angle")
        else:
            need(draw["args"] == args, "Non-rotation RNG arguments changed")
            if domain == "python":
                value = draw["value"]
                need(type(value) in (float, int) and math.isfinite(value), "Invalid native scalar draw")
                lo, hi = (0, 1) if method == "random" else args
                need(lo <= value <= hi, "Native draw outside its declared interval")
            else:
                value = draw["value"]
                need(isinstance(value, dict) and set(value) == {"array_dtype", "shape", "values"} and
                     value["array_dtype"] == "float64" and value["shape"] == [3] and len(value["values"]) == 3 and
                     all(type(v) in (float, int) and math.isfinite(v) and -1 <= v <= 1 for v in value["values"]),
                     "Malformed HSV draw")
    albu = row["albumentations"]
    need(isinstance(albu, list) and len(albu) == 1, "Expected one actual private Compose call")
    event = albu[0]
    need(set(event) == {"process_initial_seed", "before", "after", "applied_params"}, "Malformed Compose observation")
    seed = event["process_initial_seed"]
    need(type(seed) is int and 0 <= seed < 2**64, "Invalid observed process seed")
    for phase in ("before", "after"):
        nodes = event[phase]
        need(len(nodes) == 8, "Private generator graph changed")
        for i, node in enumerate(nodes):
            need(set(node) == {"path", "type", "seed", "py_random", "random_generator"} and
                 node["path"] == ("compose" if i == 0 else "transform/" + str(i - 1)) and
                 node["type"] == ("Compose" if i == 0 else ALBU_LEAVES[i - 1][0]) and node["seed"] == seed,
                 "Private node identity/seed changed")
            for name in ("py_random", "random_generator"):
                state = node[name]
                keys = {"alias", "type", "state_sha256"} | ({"bit_generator"} if name == "random_generator" else set())
                need(set(state) == keys and isinstance(state["alias"], str) and state["alias"].startswith("generator/") and
                     isinstance(state["type"], str) and _hash_text(state["state_sha256"]), "Malformed private RNG state")
    need(len(event["applied_params"]) == 7, "Missing private transform decisions")
    for i, params in enumerate(event["applied_params"]):
        name, probability = ALBU_LEAVES[i]
        need(set(params) == {"name", "p", "applied", "params"} and params["name"] == name and
             params["p"] == probability and type(params["applied"]) is bool and isinstance(params["params"], dict) and
             params["applied"] == bool(params["params"]), "Malformed actual private parameters")
        if probability == 0:
            need(not params["applied"], "Disabled private transform was applied")
    # Canonical JSON rejects nonfinite data anywhere, including private parameters.
    _json(row)


def compare_rotation_trace_batches(reference, candidate):
    """Validate and compare two lists from take_batch(), allowing only 5/0 angle values.

    This function is pure stdlib and supports immediate candidate-batch checks and
    streamed full-run verification. Ordering/count across batches is also checked
    by the runner, which binds each consumed-batch row to its receipt.
    """
    need(isinstance(reference, list) and isinstance(candidate, list) and reference and
         len(reference) == len(candidate), "Different or empty augmentation batch")
    changed_angles = 0
    for old, new in zip(reference, candidate):
        _validate_row(old, 5.0)
        _validate_row(new, 0.0)
        old_copy = json.loads(_json(old))
        new_copy = json.loads(_json(new))
        for record in (old_copy, new_copy):
            angle = record["native_draws"][3]
            angle["args"], angle["value"] = "declared_rotation_treatment", "declared_rotation_treatment"
        need(old_copy == new_copy, "Non-rotation augmentation trace differs for " + old["image_id"])
        changed_angles += old["native_draws"][3]["value"] != new["native_draws"][3]["value"]
    return {"images": len(reference), "angle_values_different": changed_angles,
            "non_rotation_trace_equal": True, "augmented_pixel_equality_required": False}


class _RNGProxy:
    def __init__(self, target, recorder, domain):
        self._target, self._recorder, self._domain = target, recorder, domain

    def __getattr__(self, name):
        target = getattr(self._target, name)
        if not callable(target):
            return target

        def observed(*args, **kwargs):
            active = self._recorder._active
            if active is None:
                return target(*args, **kwargs)
            frame = sys._getframe(1)
            need(Path(frame.f_code.co_filename).resolve() == self._recorder._native_path,
                 "Unexpected caller of the native RNG proxy")
            need(name in {"uniform", "random"}, "Unexpected native RNG API: " + name)
            owner = frame.f_locals.get("self")
            observation = {"domain": self._domain, "method": name, "owner": type(owner).__name__,
                           "function": frame.f_code.co_name, "line": frame.f_lineno,
                           "direction": getattr(owner, "direction", None),
                           "args": _freeze(args), "kwargs": _freeze(kwargs)}
            value = target(*args, **kwargs)
            observation["value"] = _freeze(value)
            active["native_draws"].append(observation)
            return value
        return observed


class _NumpyProxy:
    def __init__(self, target, recorder):
        self._target = target
        self.random = _RNGProxy(target.random, recorder, "numpy")

    def __getattr__(self, name):
        return getattr(self._target, name)


class _RotationTrace:
    """Internal observational core; public installation below verifies real sources."""
    def __init__(self, dataset, native, compose, degrees, seed_reader, provenance, validate_graph):
        self._dataset, self._native, self._compose = dataset, native, compose
        self._degrees, self._seed_reader = degrees, seed_reader
        self._provenance, self._validate_graph = provenance, validate_graph
        self._native_path = Path(native.__file__).resolve()
        self._original_transforms = dataset.transforms
        self._py, self._np = native.random, native.np
        self._compose_class = type(compose)
        self._original_compose_call = self._compose_class.__call__
        self._active, self._pending, self._index = None, deque(), 0
        self._last_private_after, self._closed = None, False
        self._python_proxy, self._numpy_proxy = _RNGProxy(self._py, self, "python"), _NumpyProxy(self._np, self)

        def observed_compose(instance, *args, **kwargs):
            if instance is not self._compose:
                return self._original_compose_call(instance, *args, **kwargs)
            try:
                return self._observe_compose(instance, *args, **kwargs)
            except BaseException:
                self.close()
                raise
        self._compose_hook = observed_compose
        try:
            native.random, native.np = self._python_proxy, self._numpy_proxy
            self._compose_class.__call__ = self._compose_hook
            dataset.transforms = self
        except BaseException:
            self.close()
            raise

    def __repr__(self):
        return repr(self._original_transforms)

    def __getattr__(self, name):
        return getattr(self._original_transforms, name)

    def provenance(self):
        return json.loads(_json(self._provenance))

    def _observe_compose(self, instance, *args, **kwargs):
        need(self._active is not None, "Tracked Compose called outside the wrapped TRAIN pipeline")
        need(not args and set(kwargs) == {"image"}, "Unexpected spatial/private Compose input")
        self._validate_graph()
        seed = self._seed_reader()
        before = _private_state(instance)
        need(all(n["seed"] == seed for n in before), "Native seed guard did not establish consistent markers")
        if self._last_private_after is not None:
            need(before == self._last_private_after, "Private RNGs changed between observed TRAIN presentations")
        result = self._original_compose_call(instance, *args, **kwargs)
        after = _private_state(instance)
        need(seed == self._seed_reader(), "Process seed changed during Compose")
        params = [{"name": type(t).__name__, "p": t.p, "applied": bool(t.params), "params": _freeze(t.params)}
                  for t in instance.transforms]
        self._active["albumentations"].append({"process_initial_seed": seed, "before": before,
                                               "after": after, "applied_params": params})
        self._last_private_after = after
        return result

    def __call__(self, labels):
        need(not self._closed and self._active is None, "Closed or reentrant augmentation trace")
        try:
            self._validate_graph()
            need(self._native.random is self._python_proxy and self._native.np is self._numpy_proxy and
                 self._compose_class.__call__ is self._compose_hook, "Instrumentation hook changed")
            row = {"schema": SCHEMA, "image_index": self._index, "image_id": Path(labels["im_file"]).stem,
                   "source_image": _array(labels["img"]), "source_labels_sha256": _sha(_source_labels(labels)),
                   "global_before": _global_state(self._py, self._np.random), "native_draws": [], "albumentations": []}
            self._active = row
            result = self._original_transforms(labels)
            row["global_after"] = _global_state(self._py, self._np.random)
            _validate_row(row, self._degrees)
            self._pending.append(row)
            self._index += 1
            return result
        except BaseException:
            self.close()
            raise
        finally:
            self._active = None

    def take_batch(self, image_ids):
        try:
            need(not self._closed and len(self._pending) == len(image_ids), "Trace/consumed-batch count differs")
            rows = list(self._pending)
            need([r["image_id"] for r in rows] == list(image_ids), "Trace/consumed source order differs")
            self._pending.clear()
            return rows
        except BaseException:
            self.close()
            raise

    def close(self):
        global _INSTALLED
        if self._closed:
            return
        self._closed = True
        if self._dataset.transforms is self:
            self._dataset.transforms = self._original_transforms
        if self._native.random is self._python_proxy:
            self._native.random = self._py
        if self._native.np is self._numpy_proxy:
            self._native.np = self._np
        if self._compose_class.__call__ is self._compose_hook:
            self._compose_class.__call__ = self._original_compose_call
        if _INSTALLED is self:
            _INSTALLED = None


def install_rotation_trace(dataset, expected_degrees, get_process_initial_seed, *, workers=0):
    """Install only on the authenticated, fresh R127 native TRAIN pipeline.

    Pass the pinned resolved workers value (zero). The caller owns close() in a
    finally block around training; a transform/take_batch exception also restores
    hooks immediately. Installation never seeds, restores, or consumes an RNG.
    """
    global _INSTALLED
    need(_INSTALLED is None, "Only one TRAIN trace may be installed in this process")
    need(type(workers) is int and workers == 0, "R127 tracing requires workers=0")
    need(type(expected_degrees) in (int, float) and expected_degrees in (0, 5), "Expected degrees 5 or 0")
    need(callable(get_process_initial_seed), "A process-initial-seed reader is required")
    native = importlib.import_module("ultralytics.data.augment")
    albu = importlib.import_module("albumentations")
    need(importlib.metadata.version("ultralytics") == "8.4.182" and albu.__version__ == "2.0.8" and
         importlib.metadata.version("albucore") == "0.0.24", "Pinned augmentation package versions differ")
    need(_file_sha(native.__file__) == NATIVE_SHA256, "Native augmentation source differs")
    need(native.random is random, "Native Python RNG module is already replaced")
    for name, cls in (("composition.py", albu.Compose), ("transforms_interface.py", albu.BasicTransform)):
        need(_file_sha(inspect.getfile(cls)) == ALBU_SOURCE_SHA256[name], "Private RNG source differs: " + name)
    pipeline = dataset.transforms
    need(type(pipeline) is native.Compose and len(pipeline.transforms) == 8, "Unexpected top-level TRAIN graph")
    pre, mixup, cutmix, wrapper, hsv, vertical, horizontal, fmt = pipeline.transforms
    need(type(pre) is native.Compose and len(pre.transforms) == 3, "Unexpected native pre-transform graph")
    mosaic, copy_paste, affine = pre.transforms
    pairs = [(mosaic, "Mosaic"), (copy_paste, "CopyPaste"), (affine, "RandomPerspective"),
             (mixup, "MixUp"), (cutmix, "CutMix"), (wrapper, "Albumentations"), (hsv, "RandomHSV"),
             (vertical, "RandomFlip"), (horizontal, "RandomFlip"), (fmt, "Format")]
    need(all(type(obj) is getattr(native, name) for obj, name in pairs), "Native transform type changed")
    compose = wrapper.transform
    need(compose is not None and type(compose) is albu.Compose, "Real Albumentations Compose is required")
    objects = tuple(id(obj) for obj, _ in pairs)
    leaves = tuple(id(t) for t in compose.transforms)

    def graph_config():
        need(dataset.transforms is pipeline or dataset.transforms is _INSTALLED, "TRAIN pipeline was replaced")
        need(tuple(id(obj) for obj in [*pre.transforms, *pipeline.transforms[1:]]) == objects,
             "Native transform graph changed")
        need(mixup.pre_transform is pre and cutmix.pre_transform is pre, "Native pre-transform aliases changed")
        need(all(t.p == 0 for t in (mosaic, copy_paste, mixup, cutmix)) and copy_paste.mode == "flip",
             "Mixing is outside the declared rotation treatment")
        need(affine.degrees == expected_degrees and affine.translate == .05 and affine.scale == .15 and
             affine.shear == 0 and affine.perspective == 0 and not affine.preserve_obb, "Affine recipe changed")
        need(wrapper.transform is compose and wrapper.p == 1 and not wrapper.contains_spatial and
             wrapper.topology_transforms == [], "Nonspatial native Albumentations wrapper changed")
        need(tuple(id(t) for t in compose.transforms) == leaves and len(leaves) == len(ALBU_LEAVES) and compose.p == 1,
             "Private Compose graph changed")
        need(all(type(t) is getattr(albu, name) and t.p == probability and not isinstance(t, albu.DualTransform)
                 for t, (name, probability) in zip(compose.transforms, ALBU_LEAVES)), "Private transform graph/settings changed")
        need([hsv.hgain, hsv.sgain, hsv.vgain] == [.01, .2, .2] and
             [vertical.direction, vertical.p, horizontal.direction, horizontal.p] == ["vertical", 0, "horizontal", .5] and
             vertical.flip_idx == horizontal.flip_idx == wrapper.flip_idx == [1, 0], "HSV/flip recipe changed")
        need(fmt.bgr == 0 and fmt.return_keypoint and not fmt.return_mask and not fmt.return_obb and fmt.normalize,
             "Unexpected format transform")
        native_config = []
        for obj, name in pairs:
            attrs = {k: _freeze(v) for k, v in vars(obj).items()
                     if k not in {"dataset", "pre_transform", "transform", "topology_transforms"}}
            if name == "RandomPerspective":
                attrs["degrees"] = "declared_rotation_treatment"
            native_config.append({"type": name, "attributes": attrs})
        return {"native": native_config, "private": _freeze(compose.to_dict_private())}

    initial_config = graph_config()

    def validate_graph():
        need(graph_config() == initial_config, "Augmentation configuration changed after trace installation")

    provenance = {"schema": "rotation-augmentation-provenance-r127-v1", "expected_degrees": expected_degrees,
                  "native_commit": NATIVE_COMMIT, "native_sha256": NATIVE_SHA256,
                  "albumentations": "2.0.8", "albucore": "0.0.24", "private_core_source_sha256": ALBU_SOURCE_SHA256,
                  "private_leaf_source_sha256": {name: _file_sha(inspect.getfile(type(t)))
                                                  for t, (name, _) in zip(compose.transforms, ALBU_LEAVES)},
                  "configuration": initial_config, "workers": workers, "resume_supported": False,
                  "private_capture_after_native_seed_guard": True, "observer_draws_or_reseeds": False,
                  "pixel_or_target_equality_claim": False}
    _INSTALLED = _RotationTrace(dataset, native, compose, expected_degrees, get_process_initial_seed,
                                provenance, validate_graph)
    return _INSTALLED
