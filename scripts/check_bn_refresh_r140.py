"""Synthetic-only numerical/transactional checks; no project data or weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

from refresh_bn_r140 import CalibrationBatch, refresh_batchnorm_population, tensor_sha256


NUMERICAL = []


def snapshot(model):
    return {"state": {key: tensor_sha256(value) for key, value in model.state_dict().items()},
            "flags": [(name, module.training) for name, module in model.named_modules()],
            "momentum": [(name, module.momentum) for name, module in model.named_modules()
                         if isinstance(module, nn.modules.batchnorm._BatchNorm)],
            "parameters": [(name, p.requires_grad, None if p.grad is None else tensor_sha256(p.grad))
                           for name, p in model.named_parameters()]}


def inputs(count=10, dtype=torch.float64, varied_spatial=True):
    values, names = [], [f"synthetic_{i:03}" for i in range(count)]
    for index, offset in enumerate(range(0, count, 4)):
        n = min(4, count - offset)
        h, w = ((4, 6), (2, 4), (6, 2))[index % 3] if varied_spatial else (2, 3)
        x = torch.arange(n * 3 * h * w, dtype=dtype).reshape(n, 3, h, w) / 13 + index * 17
        values.append(CalibrationBatch(tuple(names[offset:offset + n]), x))
    return values, names


class Probe(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1, bias=True, dtype=dtype)
        self.bn1 = nn.BatchNorm2d(2, momentum=None, dtype=dtype)
        self.pool = nn.AvgPool2d(2)
        self.bn2 = nn.BatchNorm2d(2, momentum=.23, dtype=dtype)
        self.dropout = nn.Dropout2d(.9)
        self.register_buffer("sentinel", torch.tensor([2, 9], dtype=torch.int64))
        self.shape, self.anchors, self.strides = (77,), torch.tensor([5.]), torch.tensor([8.])
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor([.5, -.7, 1.3, .2, .8, -.4], dtype=dtype).reshape(2, 3, 1, 1))
            self.conv.bias.copy_(torch.tensor([.3, -1.7], dtype=dtype))
            self.bn1.num_batches_tracked.fill_(11)
            self.bn2.num_batches_tracked.fill_(29)
        self.conv.bias.requires_grad_(False)
        self.bn2.eval()
        self.conv.weight.grad = torch.full_like(self.conv.weight, .125)

    def forward(self, x):
        assert not self.training and not self.conv.training and not self.pool.training and not self.dropout.training
        assert self.bn1.training and self.bn2.training and not torch.is_grad_enabled()
        assert all(not parameter.requires_grad for parameter in self.parameters())
        self.shape = tuple(x.shape)
        self.anchors = self.anchors + 7
        self.strides.add_(1)
        return self.dropout(self.bn2(self.pool(self.bn1(self.conv(x)))))


class Checks(unittest.TestCase):
    def numerical_case(self, dtype):
        model = Probe(dtype)
        before = snapshot(model)
        old_caches = (model.shape, model.anchors.clone(), model.strides.clone())
        batches, ids = inputs(dtype=dtype)
        captures = {"bn1": [], "bn2": []}
        hooks = [getattr(model, name).register_forward_pre_hook(
            lambda module, args, name=name: captures[name].append(args[0].detach().clone())) for name in captures]
        progress = []
        try:
            audit = refresh_batchnorm_population(model, batches, expected_ids=ids, on_batch=progress.append)
        finally:
            for hook in hooks:
                hook.remove()
        after = snapshot(model)
        changed = {key for key in before["state"] if before["state"][key] != after["state"][key]}
        self.assertEqual(changed, {"bn1.running_mean", "bn1.running_var", "bn2.running_mean", "bn2.running_var"})
        self.assertEqual({key: value for key, value in before.items() if key != "state"},
                         {key: value for key, value in after.items() if key != "state"})
        self.assertEqual(model.shape, old_caches[0])
        self.assertTrue(torch.equal(model.anchors, old_caches[1]))
        self.assertTrue(torch.equal(model.strides, old_caches[2]))
        self.assertEqual(audit["batch_sizes"], [4, 4, 2])
        self.assertEqual(progress[-1], {"completed_batches": 3, "completed_images": 10,
                                       "total_batches": 3, "total_images": 10})
        maximum_mean, maximum_variance = 0., 0.
        for row in audit["layers"]:
            name = row["name"]
            flat = torch.cat([x.movedim(1, 0).reshape(x.shape[1], -1).double() for x in captures[name]], dim=1)
            expected_mean, expected_variance = flat.mean(1), flat.var(1, correction=0)
            actual_mean = getattr(model, name).running_mean.double()
            actual_variance = getattr(model, name).running_var.double()
            mean_error = float((actual_mean - expected_mean).abs().max())
            variance_error = float((actual_variance - expected_variance).abs().max())
            maximum_mean, maximum_variance = max(maximum_mean, mean_error), max(maximum_variance, variance_error)
            tolerance = 2e-11 if dtype == torch.float64 else 8e-5
            torch.testing.assert_close(actual_mean, expected_mean, rtol=tolerance, atol=tolerance)
            torch.testing.assert_close(actual_variance, expected_variance, rtol=tolerance, atol=tolerance)
            self.assertEqual(row["elements_per_channel"], flat.shape[1])
            self.assertEqual(row["batch_elements"], [x.numel() // x.shape[1] for x in captures[name]])
            # Independently replay the JSON moment ledger using unshifted moments.
            count = sum(record["elements_per_channel"] for record in row["batch_moments"])
            mu = torch.zeros_like(expected_mean)
            second = torch.zeros_like(expected_mean)
            for record in row["batch_moments"]:
                n = record["elements_per_channel"]
                mean = torch.tensor(record["mean"], dtype=torch.float64)
                unbiased = torch.tensor(record["native_unbiased_variance"], dtype=torch.float64)
                mu += n * mean
                second += n * mean.square() + (n - 1) * unbiased
            mu /= count
            var = second / count - mu.square()
            torch.testing.assert_close(mu, torch.tensor(row["pooled_mean_float64"], dtype=torch.float64), rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(var, torch.tensor(row["pooled_population_variance_float64"], dtype=torch.float64), rtol=1e-11, atol=1e-11)
        self.assertEqual(audit["non_running_state_sha256_before"], audit["non_running_state_sha256_after"])
        NUMERICAL.append({"dtype": str(dtype), "maximum_mean_absolute_error": maximum_mean,
                          "maximum_population_variance_absolute_error": maximum_variance,
                          "batch_sizes": audit["batch_sizes"], "layer_element_counts":
                              {row["name"]: row["batch_elements"] for row in audit["layers"]}})

    def test_concatenated_moments_float64_unequal_batches_and_spatial_counts(self):
        self.numerical_case(torch.float64)

    def test_concatenated_moments_float32_and_full_state_invariance(self):
        self.numerical_case(torch.float32)

    def test_between_batch_mean_term_and_bessel_undo(self):
        model = nn.BatchNorm1d(1, dtype=torch.float64)
        x = torch.tensor([[0.], [2.], [4.], [6.], [30.], [34.]], dtype=torch.float64)
        batches = [CalibrationBatch(tuple("abcd"), x[:4]), CalibrationBatch(tuple("ef"), x[4:])]
        result = refresh_batchnorm_population(model, batches, expected_ids=tuple("abcdef"))
        torch.testing.assert_close(model.running_mean, x.mean(0), rtol=0, atol=1e-12)
        torch.testing.assert_close(model.running_var, x.var(0, correction=0), rtol=0, atol=1e-12)
        within_only = (4 * x[:4].var(0, correction=0) + 2 * x[4:].var(0, correction=0)) / 6
        self.assertGreater(float(model.running_var - within_only), 100.)
        self.assertEqual(result["layers"][0]["elements_per_channel"], 6)

    def test_large_offset_shifted_moments(self):
        model = nn.BatchNorm1d(1, dtype=torch.float64)
        x = 1e9 + torch.tensor([[0.], [2.], [4.], [6.], [10.], [14.]], dtype=torch.float64)
        refresh_batchnorm_population(model, [CalibrationBatch(tuple("abcd"), x[:4]),
                                             CalibrationBatch(tuple("ef"), x[4:])], expected_ids=tuple("abcdef"))
        torch.testing.assert_close(model.running_var, x.var(0, correction=0), rtol=1e-12, atol=1e-12)

    def test_full142_final_two_and_progress(self):
        model = nn.BatchNorm2d(3, dtype=torch.float32).eval().requires_grad_(False)
        batches, ids = inputs(count=142, dtype=torch.float32, varied_spatial=False)
        progress = []
        result = refresh_batchnorm_population(model, batches, expected_ids=ids, on_batch=progress.append)
        self.assertEqual(result["images"], 142)
        self.assertEqual(result["batches"], 36)
        self.assertEqual(result["batch_sizes"], [4] * 35 + [2])
        self.assertEqual(result["layers"][0]["batch_elements"], [24] * 35 + [12])
        self.assertEqual(result["layers"][0]["elements_per_channel"], 142 * 6)
        self.assertEqual(result["batches_ledger"][-1]["image_ids"], ids[-2:])
        self.assertEqual(len(progress), 36)
        self.assertEqual(progress[-1]["completed_images"], 142)
        self.assertFalse(model.training)

    def failure_case(self, model, batches, ids, message):
        before = snapshot(model)
        with self.assertRaisesRegex(RuntimeError, message):
            refresh_batchnorm_population(model, batches, expected_ids=ids)
        self.assertEqual(snapshot(model), before)

    def test_reused_bn_rolls_back(self):
        class Reused(nn.Module):
            def __init__(self):
                super().__init__(); self.bn = nn.BatchNorm2d(3)
            def forward(self, x):
                return self.bn(self.bn(x))
        batches, ids = inputs(4, torch.float32)
        self.failure_case(Reused(), batches, ids, "Reused BN")

    def test_unused_bn_rolls_back(self):
        class Unused(nn.Module):
            def __init__(self):
                super().__init__(); self.bn = nn.BatchNorm2d(3); self.unused = nn.BatchNorm2d(3)
            def forward(self, x):
                return self.bn(x)
        batches, ids = inputs(4, torch.float32)
        self.failure_case(Unused(), batches, ids, "Unused BN")

    def test_untracked_bn_stops_without_mutation(self):
        batches, ids = inputs(4, torch.float32)
        self.failure_case(nn.BatchNorm2d(3, track_running_stats=False), batches, ids, "Untracked BN")

    def test_nonfinite_second_batch_restores_first_batch_changes(self):
        batches, ids = inputs(8, torch.float32)
        batches[1].tensor[0, 0, 0, 0] = float("nan")
        self.failure_case(nn.BatchNorm2d(3), batches, ids, "Invalid calibration tensor")

    def test_nonfinite_intermediate_statistics_restored(self):
        class Nonfinite(nn.Module):
            def __init__(self):
                super().__init__(); self.bn = nn.BatchNorm2d(3)
            def forward(self, x):
                return self.bn(x * float("inf"))
        batches, ids = inputs(4, torch.float32)
        self.failure_case(Nonfinite(), batches, ids, "Nonfinite/negative batch BN")

    def test_forward_exception_and_caches_restored(self):
        class Failure(Probe):
            def forward(self, x):
                super().forward(x)
                raise RuntimeError("intentional synthetic exception")
        model = Failure(torch.float64)
        caches = (model.shape, model.anchors.clone(), model.strides.clone())
        batches, ids = inputs(4)
        self.failure_case(model, batches, ids, "intentional synthetic")
        self.assertEqual(model.shape, caches[0])
        self.assertTrue(torch.equal(model.anchors, caches[1]))
        self.assertTrue(torch.equal(model.strides, caches[2]))

    def test_non_bn_buffer_mutation_rejected_and_restored(self):
        class Mutating(nn.Module):
            def __init__(self):
                super().__init__(); self.bn = nn.BatchNorm2d(3); self.register_buffer("other", torch.tensor(0))
            def forward(self, x):
                self.other.add_(1)
                return self.bn(x)
        batches, ids = inputs(4, torch.float32)
        self.failure_case(Mutating(), batches, ids, "Non-BN state changed")

    def inference_cache_case(self, fail):
        class InferenceCache(Probe):
            def forward(self, x):
                # Native head inference replaces its cached tensors after a
                # batch-shape change, rather than mutating the old cache.
                self.strides = self.strides + 2
                out = super().forward(x)
                if fail:
                    raise RuntimeError("intentional inference-cache failure")
                return out
        model = InferenceCache(torch.float64)
        with torch.inference_mode():
            model.anchors = torch.tensor([7.])
            model.strides = torch.tensor([16.])
        refs = (model.anchors, model.strides)
        old_hashes = tuple(tensor_sha256(value) for value in refs)
        self.assertTrue(all(torch.is_inference(value) for value in refs))
        batches, ids = inputs(4)
        if fail:
            self.failure_case(model, batches, ids, "intentional inference-cache")
        else:
            refresh_batchnorm_population(model, batches, expected_ids=ids)
        self.assertIs(model.anchors, refs[0])
        self.assertIs(model.strides, refs[1])
        self.assertEqual(tuple(tensor_sha256(value) for value in refs), old_hashes)
        self.assertTrue(all(torch.is_inference(value) for value in refs))

    def test_inference_tensor_caches_restored_on_success(self):
        self.inference_cache_case(False)

    def test_inference_tensor_caches_restored_on_failure(self):
        self.inference_cache_case(True)

    def test_missing_final_batch_rejected_and_restored(self):
        batches, ids = inputs(10, torch.float32)
        self.failure_case(nn.BatchNorm2d(3), batches[:-1], ids, "Incomplete calibration cohort")

    def test_alias_bn_rejected_before_processing(self):
        class Alias(nn.Module):
            def __init__(self):
                super().__init__(); self.a = nn.BatchNorm2d(3); self.b = self.a
            def forward(self, x):
                return self.a(x)
        batches, ids = inputs(4, torch.float32)
        self.failure_case(Alias(), batches, ids, "Aliased/reused BN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing test evidence")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    evidence = {"schema": "r140-bn-synthetic-checks-v1", "passed": result.wasSuccessful(),
                "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
                "torch": torch.__version__, "device": "cpu", "actual_checkpoint_loads": 0,
                "actual_train_images_read": 0, "actual_dev_images_read": 0,
                "numerical_checks": NUMERICAL,
                "source_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                  for name in ("refresh_bn_r140.py", Path(__file__).name)}}
    target = args.output
    target.write_text(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"evidence": str(target), "passed": evidence["passed"], "tests_run": result.testsRun}))
    sys.exit(0 if result.wasSuccessful() else 1)
