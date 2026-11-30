"""Small tensor fixtures only: no Pose model, dataset or checkpoint is opened."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import torch
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.utils.torch_utils import ModelEMA
    from optimizer_observer_r98 import NativeOptimizerObserver, PROJECTION_NAME
except ImportError:
    torch = None


FIXTURE_EXECUTION_COUNTS = {"model_forwards": 0, "native_optimizer_boundaries": 0,
                            "selected_logit_autograd_calls": 0, "native_Pose_forwards": 0}


if torch is not None:
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Linear(3, 4)
            self.bn = torch.nn.BatchNorm1d(4)
            self.dropout = torch.nn.Dropout(.2)
            self.classifier = torch.nn.Linear(4, 1)
            self.unused = torch.nn.Parameter(torch.tensor([.2, -.3]))
            self.criterion = SimpleNamespace(updates=0, o2m=.8, o2o=.2)

        def forward(self, inputs):
            FIXTURE_EXECUTION_COUNTS["model_forwards"] += 1
            features = self.dropout(self.bn(self.trunk(inputs)))
            return self.classifier(features.detach()), features

    class TinyTrainer:
        optimizer_step = BaseTrainer.optimizer_step

        def __init__(self, model=None):
            self.model = model if model is not None else TinyModel()
            self.device, self.amp, self.accumulate = torch.device("cpu"), False, 2
            groups = [
                {"params": [self.model.classifier.weight, self.model.trunk.weight, self.model.unused],
                 "param_group": "weight", "weight_decay": .02, "lr": .01},
                {"params": [self.model.bn.weight, self.model.bn.bias], "param_group": "bn", "weight_decay": 0., "lr": .005},
                {"params": [self.model.classifier.bias, self.model.trunk.bias], "param_group": "bias", "weight_decay": 0., "lr": .015},
            ]
            self.optimizer = torch.optim.AdamW(groups, betas=(.8, .97), eps=1e-6)
            self.scaler = torch.amp.GradScaler("cpu", enabled=False)
            self.ema = ModelEMA(self.model)


def batch_metadata(trainer, index):
    criterion = trainer.model.criterion
    return {"batch_id": f"fixture-{index}", "global_batch_index": index,
            "branch_schedule": {"updates": criterion.updates, "one2many": criterion.o2m, "one2one": criterion.o2o}}


def assert_tree_equal(test, left, right):
    if torch.is_tensor(left):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left:
            assert_tree_equal(test, left[key], right[key])
    elif isinstance(left, (tuple, list)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_tree_equal(test, a, b)
    else:
        test.assertEqual(left, right)


@unittest.skipIf(torch is None, "CPU Torch and pinned Ultralytics are required")
class OptimizerObserverTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1729)

    def test_native_accumulation_passivity_and_existing_graph_projection(self):
        original = TinyModel()
        inputs = [torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10 + i for i in range(4)]
        rng = torch.get_rng_state().clone()
        finished = []
        observer = None
        for observed in (False, True):
            trainer = TinyTrainer(deepcopy(original))
            torch.set_rng_state(rng)
            original_clip = torch.nn.utils.clip_grad_norm_
            if observed:
                observer = NativeOptimizerObserver(trainer, capture_updates=(1, 2), classifier_prefix="classifier.")
                observer.install()
            for index, inputs_i in enumerate(inputs):
                if observed:
                    observer.record_batch(batch_metadata(trainer, index))
                logits, features = trainer.model(inputs_i)
                loss = 100 * (logits.square().mean() + .03 * features.square().mean())
                if observed and index % 2:
                    saved_grad = {name: None if p.grad is None else p.grad.clone() for name, p in trainer.model.named_parameters()}
                    saved_buffers = {name: tensor.clone() for name, tensor in trainer.model.named_buffers()}
                    saved_rng = torch.get_rng_state().clone()
                    selected = dict(trainer.model.classifier.named_parameters(prefix="classifier"))
                    gradients = torch.autograd.grad(logits[0, 0], tuple(selected.values()), retain_graph=True)
                    FIXTURE_EXECUTION_COUNTS["selected_logit_autograd_calls"] += 1
                    observer.record_classifier_projection({"original_target_id": "fixture-target-0"},
                        {name: gradient.detach() for name, gradient in zip(selected, gradients)},
                        logit_value=logits[0, 0].detach(), metadata={"features_detached": True})
                    assert_tree_equal(self, saved_grad, {name: p.grad for name, p in trainer.model.named_parameters()})
                    assert_tree_equal(self, saved_buffers, dict(trainer.model.named_buffers()))
                    self.assertTrue(torch.equal(saved_rng, torch.get_rng_state()))
                trainer.scaler.scale(loss).backward()
                if index % 2:
                    trainer.optimizer_step()
                    FIXTURE_EXECUTION_COUNTS["native_optimizer_boundaries"] += 1
                    self.assertIs(torch.nn.utils.clip_grad_norm_, original_clip)
            if observed:
                observer.close()
                self.assertNotIn("optimizer_step", trainer.__dict__)
                self.assertNotIn("unscale_", trainer.scaler.__dict__)
                self.assertNotIn("step", trainer.scaler.__dict__)
                self.assertEqual(len(trainer.optimizer._optimizer_step_pre_hooks), 0)
                self.assertEqual(len(trainer.optimizer._optimizer_step_post_hooks), 0)
            finished.append({"model": deepcopy(trainer.model.state_dict()), "optimizer": deepcopy(trainer.optimizer.state_dict()),
                             "scaler": deepcopy(trainer.scaler.state_dict()), "ema": deepcopy(trainer.ema.ema.state_dict()),
                             "ema_updates": trainer.ema.updates, "rng": torch.get_rng_state().clone(),
                             "gradients": {name: p.grad for name, p in trainer.model.named_parameters()}})
        assert_tree_equal(self, finished[0], finished[1])
        self.assertEqual(observer.summary()["optimizer_step_invocations"], 2)
        self.assertEqual(observer.summary()["observer_model_forwards"], 0)
        for index, record in enumerate(observer.records, 1):
            self.assertEqual(record["contributing_batch_count"], 2)
            self.assertEqual(record["native_events"], ["unscale", "clip", "scaler_step"])
            self.assertEqual(record["gradient_parameters_remaining_after_zero"], 0)
            self.assertLessEqual(record["full_gradient_l2_fp64_after_clip"], 10.000002)
            self.assertEqual(record["classifier_clipping_reconstruction_max_abs_error"], 0.)
            self.assertEqual(record["ema_after"]["updates"] - record["ema_before"]["updates"], 1)
            self.assertFalse(record["amp_step_skipped"])
            raw = observer.snapshots[index]
            independently_projected = sum(float((raw[f"projection/000/jacobian/{name}"].double()
                                                   * raw[f"parameter_delta_fp64/{name}"]).sum()) for name in observer.classifier)
            self.assertEqual(record["classifier_projections"][0][PROJECTION_NAME], independently_projected)
            self.assertFalse(record["classifier_projections"][0]["full_model_logit_change_measured"])
        json.dumps(observer.records, allow_nan=False)
        json.dumps(observer.summary(), allow_nan=False)

    def test_zero_learning_rate_advances_moments_without_claiming_amp_skip(self):
        trainer = TinyTrainer()
        for group in trainer.optimizer.param_groups:
            group["lr"] = 0.
        for parameter in trainer.model.parameters():
            parameter.grad = torch.full_like(parameter, .4)
        with NativeOptimizerObserver(trainer, capture_updates=(1,), classifier_prefix="classifier.") as observer:
            observer.record_batch(batch_metadata(trainer, 0))
            trainer.optimizer_step()
            FIXTURE_EXECUTION_COUNTS["native_optimizer_boundaries"] += 1
        record = observer.records[0]
        self.assertTrue(record["optimizer_state_advanced"])
        self.assertFalse(record["parameter_change_observed"])
        self.assertFalse(record["amp_step_skipped"])
        self.assertTrue(all(value == 1. for value in record["classifier_state_steps_after"].values()))

    def test_no_gradient_step_absent_owner_sink_and_unflushed_tail(self):
        trainer, captured = TinyTrainer(), []
        with NativeOptimizerObserver(trainer, capture_updates=(1,), classifier_prefix="classifier.",
                                     sink=lambda record, raw: captured.append((record, raw))) as observer:
            observer.record_batch(batch_metadata(trainer, 0))
            observer.record_classifier_projection({"target_row": 7}, None, metadata={"status": "absent_native_owner"})
            trainer.optimizer_step()
            FIXTURE_EXECUTION_COUNTS["native_optimizer_boundaries"] += 1
            observer.record_batch(batch_metadata(trainer, 1))
            trainer.model.classifier.weight.grad = torch.ones_like(trainer.model.classifier.weight)
        self.assertEqual(len(captured), 1)
        self.assertEqual(observer.snapshots, {})
        self.assertFalse(captured[0][0]["optimizer_state_advanced"])
        self.assertFalse(captured[0][0]["parameter_change_observed"])
        self.assertEqual(captured[0][0]["classifier_projections"][0]["status"], "no_supplied_jacobian")
        self.assertEqual(len(observer.summary()["pending_unstepped_batches"]), 1)
        self.assertIsNotNone(trainer.model.classifier.weight.grad)
        self.assertEqual(trainer.ema.updates, 1)

    def test_reject_enabled_amp_before_installing_hooks(self):
        trainer = TinyTrainer()
        trainer.scaler = torch.amp.GradScaler("cpu", enabled=True)
        observer = NativeOptimizerObserver(trainer, classifier_prefix="classifier.")
        with self.assertRaisesRegex(ValueError, "disabled AMP only"):
            observer.install()
        self.assertNotIn("optimizer_step", trainer.__dict__)
        self.assertEqual(len(trainer.optimizer._optimizer_step_pre_hooks), 0)

    def test_unselected_boundary_is_lightweight_and_clip_iterator_is_used_once(self):
        trainer, captured = TinyTrainer(), []
        for parameter in trainer.model.parameters():
            parameter.grad = torch.full_like(parameter, .1)
        yielded, original_parameters = [], trainer.model.parameters
        def counted_parameters(*args, **kwargs):
            for parameter in original_parameters(*args, **kwargs):
                yielded.append(id(parameter))
                yield parameter
        trainer.model.parameters = counted_parameters
        try:
            with NativeOptimizerObserver(trainer, capture_updates=(5, 40, 80), classifier_prefix="classifier.",
                                         sink=lambda record, raw: captured.append((record, raw))) as observer:
                observer.record_batch(batch_metadata(trainer, 0))
                trainer.optimizer_step()
                FIXTURE_EXECUTION_COUNTS["native_optimizer_boundaries"] += 1
        finally:
            del trainer.model.parameters
        self.assertEqual(yielded, [id(parameter) for parameter in trainer.model.parameters()])
        self.assertEqual(captured[0][1], {})
        self.assertFalse(captured[0][0]["capture_selected"])
        self.assertNotIn("full_state_sha256", captured[0][0]["ema_before"])
        self.assertNotIn("optimizer_before_keys", captured[0][0])
        self.assertEqual(observer.summary()["selected_capture_indices"], [])

    def test_finally_restores_global_clip_and_instance_methods_after_failure(self):
        trainer = TinyTrainer()
        def fail_after_unscale():
            trainer.scaler.unscale_(trainer.optimizer)
            raise RuntimeError("fixture interruption")
        trainer.optimizer_step = fail_after_unscale
        original_clip = torch.nn.utils.clip_grad_norm_
        observer = NativeOptimizerObserver(trainer, classifier_prefix="classifier.")
        with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
            with observer:
                observer.record_batch(batch_metadata(trainer, 0))
                trainer.optimizer_step()
        self.assertIs(torch.nn.utils.clip_grad_norm_, original_clip)
        self.assertIs(trainer.optimizer_step, fail_after_unscale)
        self.assertEqual(observer.summary()["native_boundary_attempts"], 1)
        self.assertEqual(observer.summary()["completed_native_boundaries"], 0)
        self.assertNotIn("step", trainer.scaler.__dict__)
        self.assertIsNone(observer._active)


if __name__ == "__main__":
    try:
        unittest.main()
    finally:
        print(json.dumps({"fixture_execution_counts": FIXTURE_EXECUTION_COUNTS}, sort_keys=True))
