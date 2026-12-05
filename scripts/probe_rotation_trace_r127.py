"""Source-derived CPU fixture for the R127 observational trace, not an image pipeline.

Uses SHA-verified native methods/RNG expressions and Albumentations core methods.
Image warping, leaf image operations, Torch, training and GPU execution are absent.
NumPy supplies arrays/RNGs and scalar matrix arithmetic; an explicit mathematical
rotation-matrix stand-in replaces cv2.getRotationMatrix2D in the fixture only.
The public installation path remains untested without the actual pinned packages.
"""

from __future__ import annotations

import __future__
import argparse
import ast
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import types

import numpy as np

import rotation_trace_r127 as trace


def load_source(path, expected):
    raw = Path(path).read_bytes()
    trace.need(hashlib.sha256(raw).hexdigest() == expected, "Fixture source hash differs: " + str(path))
    return raw.decode(), ast.parse(raw.decode())


def method_node(tree, cls, name):
    nodes = [fn for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls
             for fn in node.body if isinstance(fn, ast.FunctionDef) and fn.name == name]
    trace.need(len(nodes) == 1, "Fixture method selection is ambiguous")
    return deepcopy(nodes[0])


def compile_method(node, namespace, filename):
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(filename), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace.pop(node.name)


def fixture_types(native_path, albu_dir):
    native_text, native_tree = load_source(native_path, trace.NATIVE_SHA256)
    source_trees = {}
    sources = {"native_augment.py": {"sha256": trace.NATIVE_SHA256, "bytes": len(native_text.encode())}}
    for name, expected in trace.ALBU_SOURCE_SHA256.items():
        text, tree = load_source(albu_dir / name, expected)
        source_trees[name] = tree
        sources[name] = {"sha256": expected, "bytes": len(text.encode())}

    a = {"np": np, "random": random}
    seed_calls = []

    class BasicTransform:
        def __init__(self, probability):
            self.p = probability
            self.seed = None
            self.py_random = random.Random(None)
            self.random_generator = np.random.default_rng(None)
            self.params = {}
            self.replay_mode = self.applied_in_replay = self.deterministic = False
            self.targets_as_params = []

        def get_params(self):
            # Deliberately synthetic leaf parameters: exercise both real private
            # generators without pretending to execute Blur/CLAHE image methods.
            return {"fixture_scalar": self.py_random.uniform(.1, .9),
                    "fixture_vector": self.random_generator.uniform(.2, .8, size=2)}

        def apply_with_params(self, params, **kwargs):
            return kwargs

    class BaseCompose:
        pass

    class Compose(BaseCompose):
        def __init__(self):
            self.transforms = [type(name, (BasicTransform,), {})(p) for name, p in trace.ALBU_LEAVES]
            self.p, self.seed = 1.0, None
            self.py_random = random.Random(None)
            self.random_generator = np.random.default_rng(None)
            self.save_applied_params, self.main_compose = False, True

        def preprocess(self, data):
            return None

        def _track_transform_params(self, transform, data):
            return None

        def check_data_post_transform(self, data):
            return data

        def postprocess(self, data):
            return data

    a.update(BasicTransform=BasicTransform, BaseCompose=BaseCompose)
    for name in ("__call__", "should_apply", "update_transform_params", "get_params_dependent_on_data", "set_random_seed"):
        fn = compile_method(method_node(source_trees["transforms_interface.py"], "BasicTransform", name),
                            a, albu_dir / "transforms_interface.py")
        setattr(BasicTransform, name, fn)
    compose_seed = compile_method(method_node(source_trees["composition.py"], "BaseCompose", "set_random_seed"),
                                  a, albu_dir / "composition.py")

    def counted_native_seed(self, seed):
        seed_calls.append(seed)
        return compose_seed(self, seed)
    BaseCompose.set_random_seed = counted_native_seed
    Compose.__call__ = compile_method(method_node(source_trees["composition.py"], "Compose", "__call__"),
                                      a, albu_dir / "composition.py")

    def rotation_matrix(*, angle, center, scale):
        # No cv2 import or image warp; faithful scalar formula for this stand-in.
        alpha, beta = scale * math.cos(math.radians(angle)), scale * math.sin(math.radians(angle))
        return np.array([[alpha, beta, (1 - alpha) * center[0] - beta * center[1]],
                         [-beta, alpha, beta * center[0] + (1 - alpha) * center[1]]])

    native = types.ModuleType("r127_native_rng_fixture")
    native.__file__ = str(native_path)
    native.__dict__.update(random=random, np=np, math=math,
                           cv2=types.SimpleNamespace(getRotationMatrix2D=rotation_matrix),
                           torch=types.SimpleNamespace(initial_seed=lambda: 47))
    methods = {}
    for cls, name in (("BaseMixTransform", "__call__"), ("RandomPerspective", "_compute_affine_matrix"),
                      ("RandomFlip", "get_params"), ("Albumentations", "__call__")):
        methods[(cls, name)] = compile_method(method_node(native_tree, cls, name), vars(native), native_path)

    hsv = method_node(native_tree, "RandomHSV", "apply_image")
    statement = next(node for node in ast.walk(hsv) if isinstance(node, ast.Assign) and
                     any(isinstance(t, ast.Name) and t.id == "r" for t in node.targets))
    hsv.body = [statement, ast.copy_location(ast.Return(value=ast.Name(id="r", ctx=ast.Load())), statement)]
    hsv_method = compile_method(hsv, vars(native), native_path)
    formatter = method_node(native_tree, "Format", "_format_img")
    condition = next(node.test for node in ast.walk(formatter) if isinstance(node, ast.IfExp))
    formatter.body = [ast.copy_location(ast.Return(value=condition), condition)]
    format_method = compile_method(formatter, vars(native), native_path)

    classes = {}
    for name in ("Mosaic", "MixUp", "CutMix"):
        classes[name] = type(name, (), {"__call__": methods[("BaseMixTransform", "__call__")]})
    classes["RandomPerspective"] = type("RandomPerspective", (), {"_compute_affine_matrix": methods[("RandomPerspective", "_compute_affine_matrix")]})
    classes["RandomFlip"] = type("RandomFlip", (), {"get_params": methods[("RandomFlip", "get_params")]})
    classes["Albumentations"] = type("Albumentations", (), {"__call__": methods[("Albumentations", "__call__")]})
    classes["RandomHSV"] = type("RandomHSV", (), {"apply_image": hsv_method})
    classes["Format"] = type("Format", (), {"_format_img": format_method})

    def make(degrees):
        objects = {name: cls() for name, cls in classes.items()}
        for name in ("Mosaic", "MixUp", "CutMix"):
            objects[name].p = 0.0
        affine = objects["RandomPerspective"]
        affine.degrees, affine.scale, affine.translate, affine.shear, affine.perspective = degrees, .15, .05, 0.0, 0.0
        private = Compose()
        wrapper = objects["Albumentations"]
        wrapper.p, wrapper.transform, wrapper.contains_spatial = 1.0, private, False
        hsv_obj = objects["RandomHSV"]
        hsv_obj.hgain, hsv_obj.sgain, hsv_obj.vgain = .01, .2, .2
        vertical, horizontal = classes["RandomFlip"](), classes["RandomFlip"]()
        vertical.direction, vertical.p, vertical.flip_idx = "vertical", 0, [1, 0]
        horizontal.direction, horizontal.p, horizontal.flip_idx = "horizontal", .5, [1, 0]
        objects["Format"].bgr = 0

        class Pipeline:
            def __init__(self):
                self.raise_after = False

            def __call__(self, labels):
                objects["Mosaic"](labels)
                matrix, scale = affine._compute_affine_matrix(labels["img"], (16, 16))
                objects["MixUp"](labels)
                objects["CutMix"](labels)
                wrapper(labels)
                gains = hsv_obj.apply_image(labels)
                flips = [vertical.get_params(labels), horizontal.get_params(labels)]
                bgr = objects["Format"]._format_img(types.SimpleNamespace(shape=(3, 8, 16)))
                if self.raise_after:
                    raise RuntimeError("intentional fixture interruption")
                return {"matrix": trace._freeze(matrix), "scale": scale, "gains": trace._freeze(gains),
                        "flips": trace._freeze(flips), "format_decision": bgr,
                        "private_params": [trace._freeze(t.params) for t in private.transforms]}
        dataset = types.SimpleNamespace(transforms=Pipeline())
        return dataset, private
    return native, make, sources, seed_calls


def labels(index):
    boxes = np.array([[.5, .5, .6, .2]], dtype=np.float32)
    inst = types.SimpleNamespace(bboxes=boxes, normalized=True,
                                segments=np.zeros((0, 0, 2), dtype=np.float32),
                                keypoints=np.array([[[.2, .6, 2], [.8, .6, 2]]], dtype=np.float32),
                                _bboxes=types.SimpleNamespace(format="xywh"))
    return {"im_file": f"fixture_{index:04d}.png", "img": np.zeros((8, 16, 3), dtype=np.uint8),
            "cls": np.zeros((1, 1), dtype=np.float32), "instances": inst}


def rejected(call):
    try:
        call()
    except trace.TraceError:
        return True
    raise AssertionError("Malformed/tampered fixture unexpectedly passed")


def run_probe(native_path, albu_dir):
    native, make, sources, seed_calls = fixture_types(native_path, albu_dir)

    def run(degrees, observed, count=128):
        random.seed(47)
        np.random.seed(47)
        seed_calls.clear()
        dataset, private = make(degrees)
        original_pipeline, original_call = dataset.transforms, type(private).__call__
        recorder = (trace._RotationTrace(dataset, native, private, degrees, lambda: 47,
                                         {"fixture_only": True}, lambda: None) if observed else None)
        outputs, rows = [], []
        try:
            for i in range(count):
                outputs.append(dataset.transforms(labels(i)))
                if observed:
                    rows.extend(recorder.take_batch([f"fixture_{i:04d}"]))
            state = {"global": trace._global_state(random, np.random), "private": trace._private_state(private)}
        finally:
            if recorder:
                recorder.close()
        assert dataset.transforms is original_pipeline and type(private).__call__ is original_call
        assert native.random is random and native.np is np
        return {"outputs": outputs, "rows": rows, "state": state, "seed_calls": list(seed_calls)}

    baseline = run(5.0, False)
    control = run(5.0, True)
    candidate = run(0.0, True)
    assert baseline["outputs"] == control["outputs"]
    assert baseline["state"] == control["state"]
    assert baseline["seed_calls"] == control["seed_calls"] == candidate["seed_calls"] == [47]
    paired = [trace.compare_rotation_trace_batches([a], [b]) for a, b in zip(control["rows"], candidate["rows"])]
    assert sum(x["angle_values_different"] for x in paired) == 128
    assert control["state"] == candidate["state"]
    applied = sum(p["applied"] for row in control["rows"] for p in row["albumentations"][0]["applied_params"])
    assert applied > 0, "Fixture must actually exercise private transform parameter sampling"
    assert control["outputs"][0]["matrix"] != candidate["outputs"][0]["matrix"]

    base_old, base_new = control["rows"][0], candidate["rows"][0]
    mutations = {
        "removed_rotation_draw": lambda r: r["native_draws"].pop(3),
        "wrong_rotation_bounds": lambda r: r["native_draws"][3].update(args=[-1, 1]),
        "nonzero_candidate_rotation": lambda r: r["native_draws"][3].update(value=1.0),
        "changed_hsv_draw": lambda r: r["native_draws"][12]["value"]["values"].__setitem__(0, .123456),
        "changed_flip_draw": lambda r: r["native_draws"][14].update(value=.123456),
        "changed_source_label": lambda r: r.update(source_labels_sha256="a" * 64),
        "changed_image_order": lambda r: r.update(image_id="different_source"),
        "missing_private_call": lambda r: r.update(albumentations=[]),
        "changed_private_alias": lambda r: r["albumentations"][0]["before"][1]["py_random"].update(alias="generator/99"),
        "changed_private_state": lambda r: r["albumentations"][0]["after"][1]["py_random"].update(state_sha256="a" * 64),
        "changed_private_params": lambda r: r["albumentations"][0]["applied_params"][0].update(applied=True, params={"shape": [8, 16, 3]}),
        "changed_global_state": lambda r: r["global_after"].update(numpy_sha256="a" * 64),
    }
    failures = {}
    for name, mutate in mutations.items():
        changed = deepcopy(base_new)
        mutate(changed)
        failures[name] = rejected(lambda: trace.compare_rotation_trace_batches([base_old], [changed]))

    def new_observer():
        random.seed(47)
        np.random.seed(47)
        dataset, private = make(5.0)
        recorder = trace._RotationTrace(dataset, native, private, 5.0, lambda: 47,
                                         {"fixture_only": True}, lambda: None)
        return dataset, private, recorder

    dataset, private, recorder = new_observer()
    dataset.transforms(labels(0)); recorder.take_batch(["fixture_0000"])
    private.set_random_seed(47)
    failures["per_image_reseed_rejected"] = rejected(lambda: dataset.transforms(labels(1)))
    assert native.random is random and native.np is np and recorder._closed

    dataset, private, recorder = new_observer()
    dataset.transforms(labels(0)); recorder.take_batch(["fixture_0000"])
    private.transforms[1].py_random = private.transforms[0].py_random
    failures["changed_alias_between_presentations_rejected"] = rejected(lambda: dataset.transforms(labels(1)))
    assert recorder._closed and native.random is random and native.np is np

    dataset, private, recorder = new_observer()
    recorder._original_transforms.raise_after = True
    try:
        dataset.transforms(labels(0))
    except RuntimeError as error:
        assert str(error) == "intentional fixture interruption"
    else:
        raise AssertionError("Fixture interruption did not propagate")
    assert recorder._closed and native.random is random and native.np is np
    failures["hooks_restored_after_transform_exception"] = True

    dataset, private, recorder = new_observer()
    other_dataset, other_private = make(5.0)
    other_private.set_random_seed(47)
    other_private(image=labels(0)["img"])
    assert not recorder._pending and recorder._active is None
    dataset.transforms(labels(0))
    failures["wrong_consumed_image_identity_rejected"] = rejected(lambda: recorder.take_batch(["wrong"]))
    assert recorder._closed and native.random is random and native.np is np
    failures["unrelated_compose_not_traced"] = True
    failures["workers_nonzero_rejected_before_package_import"] = rejected(
        lambda: trace.install_rotation_trace(None, 5.0, lambda: 47, workers=1))

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "altered.py"
        path.write_bytes(Path(native_path).read_bytes() + b"\n")
        failures["changed_source_rejected"] = rejected(lambda: load_source(path, trace.NATIVE_SHA256))

    return {"schema": "rotation-trace-source-fixture-r127-v1", "status": "pass",
            "runtime": {"python": sys.version.split()[0], "numpy": np.__version__}, "sources": sources,
            "source_derived_presentations_per_path": 128, "native_rng_calls_per_presentation": 16,
            "private_applied_fixture_transforms": applied,
            "observed_unobserved_outputs_and_final_rng_states_identical": True,
            "native_first_seed_calls_unchanged": [47], "added_observer_draws_or_reseeds": 0,
            "rotation_pair_nonrotation_traces_equal": True, "rotation_matrices_different": True,
            "negative_controls": failures,
            "limits": ["AST-derived RNG/control-flow fixture with synthetic leaf parameter methods and a mathematical cv2 stand-in.",
                       "No native image warp or Albumentations leaf image operation, Torch model, optimizer or GPU was executed.",
                       "Actual package installation, full TRAIN loader and prefix training remain unvalidated here.",
                       "The observer records generator-position digests, not a resumable RNG checkpoint."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--albumentations-source-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_probe(args.native_source.resolve(), args.albumentations_source_dir.resolve()),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
