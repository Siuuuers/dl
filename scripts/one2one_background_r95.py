#!/usr/bin/env python3
"""One-to-one background exponent one in the unchanged native Pose26 graph.

Both arms retain beta-two foreground QFL. Only actual native one-to-one
background in the candidate receives p * BCE(p, 0). No target-zero proxy is
used. The R94 controller and native guards are preserved in a separate module
so that earlier experiment source hashes remain valid.
"""
from collections import Counter
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path

NATIVE_SOURCE_HASHES = {
    'utils/loss.py': 'f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2',
    'utils/tal.py': '7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd',
    'engine/trainer.py': '7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655',
    'data/augment.py': '802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3',
}
SPEC = {
    'baseline': 'QFL_beta2_both_branches',
    'candidate': 'QFL_beta2_except_one2one_actual_native_background_exponent1',
    'foreground_source': 'native_assigner_result_element_3_before_BCE_not_soft_target_zero',
    'one2one_background_focal_beta': {'reference': 2, 'candidate': 1},
    'foreground_focal_beta': 2,
    'one2many_focal_beta': 2,
    'candidate_one2one_background_objective': 'p_times_BCE_with_zero_native_background_target',
    'modulation_has_gradient': True,
    'soft_targets': 'unchanged_native_detached_targets',
    'normalizer': 'original_unweighted_target_scores_sum_clamped_at_one',
    'native_class_weights_preserved': True,
    'native_assignment_and_soft_targets_preserved': True,
    'geometry_losses_unchanged': True,
    'native_branch_schedule_unchanged': True,
    'criterion_scope': 'training_model_only_after_ema_creation',
    'sampling': 'ordinary_once_per_image_per_epoch',
    'optimizer_accumulation_global_clipping_and_EMA_unchanged': True,
}
CRITERION_CONTRACT = {
    'model_head': 'Pose26', 'criterion': 'E2ELoss',
    'branches': ['PoseLoss26', 'PoseLoss26'], 'reg_max': 1,
    'keypoint_shape': [2, 3], 'classes': 1,
    'box_auxiliary': 'normalized_l1', 'rle_unchanged': True,
    'box_and_keypoint_losses_unchanged': True,
}
BRANCHES = ('one2many', 'one2one')
COUNT_FIELDS = (
    'targets', 'partial_targets', 'full_targets', 'assigned_partial_targets',
    'unassigned_partial_targets', 'assigned_full_targets', 'unassigned_full_targets',
    'partial_foreground_anchors', 'foreground_anchors', 'background_anchors',
    'classification_terms', 'positive_classification_terms',
    'partial_classification_terms', 'partial_positive_classification_terms',
    'modulated_classification_terms',
)
NUMERATOR_FIELDS = (
    'native_bce_numerator', 'focal_bce_numerator',
    'native_foreground_bce_numerator', 'native_background_bce_numerator',
    'focal_foreground_bce_numerator', 'focal_background_bce_numerator',
    'partial_native_bce_numerator', 'partial_focal_bce_numerator',
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def verify_native_sources():
    require(importlib.metadata.version('ultralytics') == '8.4.182', 'Pinned Ultralytics 8.4.182 required')
    package = Path(importlib.util.find_spec('ultralytics').origin).parent
    for name, expected in NATIVE_SOURCE_HASHES.items():
        require(hashlib.sha256((package / name).read_bytes()).hexdigest() == expected,
                'Native training source differs: ' + name)
    return dict(NATIVE_SOURCE_HASHES)


def quality_focal_terms(logits, targets, beta, native_terms=None):
    """Return elementwise loss; beta zero bypasses modulation exactly."""
    import torch.nn.functional as functional
    require(type(beta) is int and beta in (0, 2), 'Focal beta must be integer zero or two')
    terms = functional.binary_cross_entropy_with_logits(logits, targets, reduction='none') \
        if native_terms is None else native_terms
    if beta == 0:
        return terms
    return terms * (logits.sigmoid() - targets).abs().pow(beta)


def background_terms(logits, targets, foreground, role, branch, native_terms=None):
    """Select by the actual native foreground mask; foreground q=0 stays QFL."""
    import torch
    require(role in ('reference', 'candidate') and branch in BRANCHES, 'Unknown objective route')
    require(foreground.dtype == torch.bool and foreground.shape == targets.shape[:-1],
            'Native foreground mask shape or dtype differs')
    require(logits.shape == targets.shape and targets.shape[-1] == 1
            and bool((targets[~foreground] == 0).all()),
            'Single-class native background target contract differs')
    original = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none') \
        if native_terms is None else native_terms
    focal = quality_focal_terms(logits, targets, 2, original)
    selected = torch.where(foreground[..., None], focal, original * logits.sigmoid()) \
        if role == 'candidate' and branch == 'one2one' else focal
    return original, focal, selected


def classification_wrapper(original, role, name):
    """The assigner hook feeds one mask to one subsequent classification call."""
    import torch
    class ClassificationBCE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.original = original
            self.assigned = None
            self.capture = None

        def assignment(self, module, args, kwargs, result):
            require(self.assigned is None and self.capture is None, 'Unconsumed native assignment')
            require(len(result) == 5, 'Native assigner result contract differs')
            self.assigned = (result[2].detach().clone(), result[3].detach().bool().clone())

        def forward(self, logits, targets):
            require(self.assigned is not None and self.capture is None, 'BCE lacks a fresh native mask')
            assigned_targets, foreground = self.assigned
            self.assigned = None
            require(not targets.requires_grad and torch.equal(assigned_targets.to(targets.dtype), targets),
                    'Native detached targets changed before classification')
            require(targets.shape[-1] == 1 and bool((targets[~foreground] == 0).all()),
                    'Single-class native background target contract differs')
            original, focal, selected = background_terms(logits, targets, foreground, role, name,
                                                       self.original(logits, targets))
            self.capture = (targets.detach().clone(), original.detach().clone(), focal.detach().clone(),
                            selected.detach().clone(), foreground,
                            (logits.detach().sigmoid() - targets.detach()).abs().pow(2),
                            original.detach() * logits.detach().sigmoid())
            return selected
    return ClassificationBCE()


def make_criterion(model, role, observer=None):
    """Wrap classification only; retain the native assignment and loss bodies."""
    verify_native_sources()
    import torch
    from types import MethodType
    from ultralytics.utils.loss import E2ELoss, PoseLoss26
    from quality_focal_r61 import _observation
    require(role in ('reference', 'candidate'), 'Unknown training arm')
    native = model.init_criterion()
    head = model.model[-1]
    require(type(native) is E2ELoss and type(native.one2many) is type(native.one2one) is PoseLoss26
            and type(head).__name__ == 'Pose26' and head.reg_max == 1 and head.nc == 1
            and list(head.kpt_shape) == [2, 3]
            and native.one2many.rle_loss is not None and native.one2one.rle_loss is not None,
            'Fixed Pose26 / E2ELoss / normalized-L1 / RLE architecture differs')
    native.r95_assignment_handles = []
    for name in BRANCHES:
        branch = getattr(native, name)
        require(type(branch.bce) is torch.nn.BCEWithLogitsLoss and branch.bce.reduction == 'none'
                and branch.bce.weight is None and branch.bce.pos_weight is None,
                'Native classification BCE contract differs')
        branch.bce = classification_wrapper(branch.bce, role, name)
        native.r95_assignment_handles.append(branch.assigner.register_forward_hook(branch.bce.assignment, with_kwargs=True))
        original_method = branch.get_assigned_targets_and_loss
        def observed(self, preds, batch, _original=original_method, _name=name, **kwargs):
            result = _original(preds, batch, **kwargs)
            require(self.bce.assigned is None and self.bce.capture is not None,
                    'Native assignment/BCE calls did not consume exactly one mask')
            capture, self.bce.capture = self.bce.capture, None
            q, bce, qfl, selected, fg, modulation, exponent1 = capture
            require(torch.equal(fg, result[0][0]), 'Native foreground mask changed after BCE')
            if observer is not None:
                statistics = _observation(self, _name, batch, result[0], result[1], (q, bce, qfl, modulation), 2)
                if self.class_weights is not None:
                    selected = selected * self.class_weights
                    exponent1 = exponent1 * self.class_weights
                statistics.update(selected_bce_numerator=float(selected.sum()),
                    selected_foreground_bce_numerator=float(selected[fg].sum()),
                    selected_background_bce_numerator=float(selected[~fg].sum()),
                    foreground_zero_target_anchors=int((fg & (q[..., 0] == 0)).sum()),
                    exponent1_background_bce_numerator=float(exponent1[~fg].sum()),
                    selected_background_focal_beta=1 if role == 'candidate' and _name == 'one2one' else 2,
                    exponent1_background_anchors=int((~fg).sum()) if role == 'candidate' and _name == 'one2one' else 0,
                    actual_native_mask_used=True, mask_consumed_once=True)
                observer(statistics)
            return result
        branch.get_assigned_targets_and_loss = MethodType(observed, branch)
    return native


class One2OneBackgroundLoss:
    """Install on the training model after EMA creation and audit each consumed batch."""

    def __init__(self, image_ids, beta, role=None, protocol_sha256=None):
        require(type(beta) is int and beta == 2 and role in ('reference', 'candidate'), 'Both arms require beta-two foreground QFL')
        require(len(image_ids) == len(set(image_ids)) == 142, 'R95 requires the original fixed 142-photo inventory')
        self.image_ids, self.beta = sorted(image_ids), beta
        self.role, self.protocol_sha256 = role, protocol_sha256
        self.native_sources = verify_native_sources()
        self.epochs, self.pending, self.criterion = [], None, None
        self.exposures = Counter({image_id: 0 for image_id in self.image_ids})

    def start_epoch(self, model, ema_model, epoch):
        require(epoch == len(self.epochs) + 1 and self.pending is None, 'Loss observer epoch sequence differs')
        require(model is not ema_model, 'Loss treatment must not be installed on EMA')
        if self.criterion is None:
            self.criterion = make_criterion(model, self.role, self.record_loss)
            model.criterion = self.criterion
        require(model.criterion is self.criterion and getattr(ema_model, 'criterion', None) is not self.criterion,
                'Training-only criterion routing differs')
        self.epochs.append({'epoch': epoch, 'observed_image_ids': [], 'batches': []})

    def prepare_batch(self, batch, epoch):
        require(self.pending is None and self.epochs[-1]['epoch'] == epoch, 'Loss observer batch order differs')
        self.pending = {'consumed_tensor_sha256': consumed_tensor_digest(batch),
                        'image_ids': [Path(name).stem for name in batch['im_file']],
                        'objects': len(batch['cls']), 'statistics': {}}

    def record_loss(self, statistics):
        branch = statistics['branch']
        require(self.pending is not None and branch in BRANCHES and branch not in self.pending['statistics'],
                'Unexpected repeated loss branch call')
        require(statistics['targets'] == self.pending['objects'], 'Loss target count differs from consumed batch')
        self.pending['statistics'][branch] = statistics

    def finish_batch(self, image_ids, epoch):
        require(self.pending is not None and set(self.pending['statistics']) == set(BRANCHES)
                and self.pending['image_ids'] == image_ids and self.epochs[-1]['epoch'] == epoch,
                'Loss instrumentation did not observe the completed batch')
        require(all(image_id in self.exposures for image_id in image_ids), 'Non-training image entered loss treatment')
        record, branches = self.epochs[-1], self.pending['statistics']
        require(all(branches['one2many'][key] == branches['one2one'][key]
                    for key in ('targets', 'partial_targets', 'full_targets')), 'Native branches saw different targets')
        record['observed_image_ids'].extend(image_ids)
        record['batches'].append({'batch': len(record['batches']) + 1, 'image_ids': list(image_ids),
                                  'branches': branches,
                                  'consumed_tensor_sha256': self.pending['consumed_tensor_sha256'],
                                  'native_branch_schedule': {'updates': self.criterion.updates,
                                                           'one2many': self.criterion.o2m, 'one2one': self.criterion.o2o}})
        self.exposures.update(image_ids)
        self.pending = None

    def finish_epoch(self, epoch):
        require(self.pending is None and self.epochs[-1]['epoch'] == epoch, 'Incomplete loss epoch')
        observed = self.epochs[-1]['observed_image_ids']
        require(len(observed) == len(set(observed)) == 142 and set(observed) == set(self.exposures),
                'Ordinary per-epoch image exposure changed')

    def state(self):
        require(self.pending is None, 'Cannot record an unconsumed loss batch')
        batches = [batch for epoch in self.epochs for batch in epoch['batches']]
        return {'schema_version': 1, 'role': self.role, 'protocol_sha256': self.protocol_sha256,
                'image_ids_sha256': digest_json(self.image_ids), 'native_source_hashes': self.native_sources,
                'loss_weighting_spec_sha256': digest_json(SPEC), 'focal_beta': self.beta,
                'one2one_background_focal_beta': 1 if self.role == 'candidate' else 2,
                'epochs': self.epochs, 'images_seen': sum(self.exposures.values()), 'batches_seen': len(batches),
                'per_image': dict(sorted(self.exposures.items())),
                'assignment_totals': {branch: {name: sum(batch['branches'][branch][name] for batch in batches)
                                               for name in COUNT_FIELDS} for branch in BRANCHES},
                'criterion_contract': dict(CRITERION_CONTRACT),
                'criterion_scope': 'training_model_only_after_ema_creation'}


def validate_state(state, image_ids, beta, role=None, protocol_sha256=None, *, complete=False, trial=False):
    """Verify the observed native schedule, modulation and 142-photo exposure."""
    require(type(beta) is int and beta == 2, 'Both arms must use beta-two foreground QFL')
    require(len(image_ids) == len(set(image_ids)) == 142, 'R95 original image inventory differs')
    require(not (complete and trial), 'A trial cannot be a complete paired arm')
    require(state['schema_version'] == 1 and state['role'] == role and state['protocol_sha256'] == protocol_sha256
            and state['image_ids_sha256'] == digest_json(sorted(image_ids))
            and state['native_source_hashes'] == NATIVE_SOURCE_HASHES
            and state['loss_weighting_spec_sha256'] == digest_json(SPEC)
            and state['focal_beta'] == beta
            and state['one2one_background_focal_beta'] == (1 if role == 'candidate' else 2)
            and state['criterion_contract'] == CRITERION_CONTRACT
            and state['criterion_scope'] == 'training_model_only_after_ema_creation', 'Loss receipt identity differs')
    totals = {branch: Counter({name: 0 for name in COUNT_FIELDS}) for branch in BRANCHES}
    exposures = Counter({image_id: 0 for image_id in sorted(image_ids)})
    require(1 <= len(state['epochs']) <= 30, 'Missing or excessive loss exposure')
    batch_count = 0
    for epoch, record in enumerate(state['epochs'], 1):
        require(record['epoch'] == epoch and 1 <= len(record['batches']) <= 36, 'Loss epoch sequence differs')
        observed = []
        for index, batch in enumerate(record['batches'], 1):
            ids = batch['image_ids']
            require(isinstance(batch.get('consumed_tensor_sha256'), str) and len(batch['consumed_tensor_sha256']) == 64,
                    'Consumed augmentation tensor fingerprint missing')
            require(batch['batch'] == index and len(ids) == (2 if index == 36 else 4)
                    and set(ids) <= set(exposures), 'Loss batch identity or shape differs')
            require(set(batch['branches']) == set(BRANCHES), 'Native branch inventory differs')
            for branch, stats in batch['branches'].items():
                require(stats['branch'] == branch and all(type(stats[name]) is int and stats[name] >= 0 for name in COUNT_FIELDS),
                        'Invalid loss observation count')
                require(stats['targets'] == stats['partial_targets'] + stats['full_targets']
                        and stats['partial_targets'] == stats['assigned_partial_targets'] + stats['unassigned_partial_targets']
                        and stats['full_targets'] == stats['assigned_full_targets'] + stats['unassigned_full_targets']
                        and stats['assigned_partial_targets'] <= stats['partial_foreground_anchors'] <= stats['foreground_anchors']
                        and stats['assigned_full_targets'] <= stats['foreground_anchors'] - stats['partial_foreground_anchors']
                        and stats['classification_terms'] == stats['foreground_anchors'] + stats['background_anchors']
                        and stats['positive_classification_terms'] <= stats['foreground_anchors']
                        and stats['partial_classification_terms'] == stats['partial_foreground_anchors']
                        and stats['partial_positive_classification_terms'] <= stats['partial_classification_terms']
                        and stats['modulated_classification_terms'] == (stats['classification_terms'] if beta else 0),
                        'Inconsistent assignment or classification counts')
                numeric = (*NUMERATOR_FIELDS, 'original_target_score_sum', 'normalizer', 'partial_target_score_sum',
                           'modulation_min', 'modulation_max', 'modulation_mean',
                           'classification_loss_gain_scaled', 'classification_gain')
                require(all(isinstance(stats[name], (int, float)) and math.isfinite(stats[name]) and stats[name] >= 0
                            for name in numeric), 'Invalid QFL observation')
                score, partial = stats['original_target_score_sum'], stats['partial_target_score_sum']
                require(partial <= score + 1e-6 * max(score, 1) and stats['normalizer'] == max(score, 1)
                        and stats['focal_beta'] == beta
                        and 0 <= stats['modulation_min'] <= stats['modulation_mean'] <= stats['modulation_max'] <= 1 + 1e-6,
                        'Original normalizer, exponent or modulation bounds changed')
                for prefix in ('native', 'focal'):
                    require(math.isclose(stats[prefix + '_bce_numerator'],
                                         stats[prefix + '_foreground_bce_numerator'] + stats[prefix + '_background_bce_numerator'],
                                         rel_tol=3e-6, abs_tol=1e-5), 'Foreground/background loss partition differs')
                require(math.isclose(stats['classification_loss_gain_scaled'],
                                     stats['selected_bce_numerator'] / stats['normalizer'] * stats['classification_gain'],
                                     rel_tol=3e-6, abs_tol=1e-6), 'Classification normalization changed')
                require(stats['focal_bce_numerator'] <= stats['native_bce_numerator'] * (1 + 3e-6) + 1e-6,
                        'QFL modulation increased an element beyond native BCE')
                verify_selected_statistics(stats, role, branch)
                if beta == 0:
                    require(stats['modulation_min'] == stats['modulation_mean'] == stats['modulation_max'] == 1
                            and stats['focal_bce_numerator'] == stats['native_bce_numerator'],
                            'Control differs from unmodulated native BCE')
                totals[branch].update({name: stats[name] for name in COUNT_FIELDS})
            require(all(batch['branches']['one2many'][key] == batch['branches']['one2one'][key]
                        for key in ('targets', 'partial_targets', 'full_targets')), 'Branches saw different target inventories')
            o2m = .8 if epoch == 1 else max(1 - (epoch - 1) / 29, 0) * (.8 - .1) + .1
            require(batch['native_branch_schedule'] == {'updates': epoch - 1, 'one2many': o2m, 'one2one': max(1 - o2m, 0)},
                    'Native E2E branch schedule changed')
            observed.extend(ids)
            batch_count += 1
        require(observed == record['observed_image_ids'] and len(observed) == len(set(observed)),
                'Ordinary image exposure repeats or differs')
        if complete or epoch < len(state['epochs']):
            require(len(observed) == 142 and set(observed) == set(exposures), 'Incomplete ordinary image epoch')
        exposures.update(observed)
    require(state['images_seen'] == sum(exposures.values()) and state['batches_seen'] == batch_count
            and state['per_image'] == dict(sorted(exposures.items()))
            and state['assignment_totals'] == {branch: dict(value) for branch, value in totals.items()}, 'Loss receipt totals differ')
    if complete:
        require(len(state['epochs']) == 30 and batch_count == 1080 and state['images_seen'] == 4260
                and set(exposures.values()) == {30}, 'Completed loss exposure differs from fixed budget')
    if trial:
        require(len(state['epochs']) == 1 and batch_count == 4 and state['images_seen'] == 16,
                'Resource trial must observe exactly four ordinary batches')
    return {'images_seen': state['images_seen'], 'batches_seen': batch_count, 'epochs_seen': len(state['epochs']),
            'assignment_totals': {branch: dict(value) for branch, value in totals.items()}}


def consumed_tensor_digest(batch):
    value = hashlib.sha256()
    for key in ('img', 'batch_idx', 'cls', 'bboxes', 'keypoints'):
        tensor = batch[key].detach().cpu().contiguous()
        value.update(key.encode() + str(tensor.dtype).encode() + str(tuple(tensor.shape)).encode() + tensor.numpy().tobytes())
    return value.hexdigest()


def verify_selected_statistics(stats, role, branch):
    modified = role == 'candidate' and branch == 'one2one'
    require(role in ('reference', 'candidate') and branch in BRANCHES, 'Unknown observation route')
    require(stats['actual_native_mask_used'] is True and stats['mask_consumed_once'] is True,
            'Missing native-mask consumption proof')
    require(0 <= stats['foreground_zero_target_anchors'] <= stats['foreground_anchors']
            and stats['exponent1_background_anchors'] == (stats['background_anchors'] if modified else 0)
            and stats['selected_background_focal_beta'] == (1 if modified else 2),
            'Background-only treatment inventory differs')
    exponent1 = stats['exponent1_background_bce_numerator']
    lower, upper = stats['focal_background_bce_numerator'], stats['native_background_bce_numerator']
    require(math.isfinite(exponent1) and exponent1 >= 0
            and lower <= exponent1 * (1 + 3e-6) + 1e-6
            and exponent1 <= upper * (1 + 3e-6) + 1e-6,
            'Exponent-one background loss is outside its QFL/BCE bounds')
    fg = stats['focal_foreground_bce_numerator']
    bg = exponent1 if modified else stats['focal_background_bce_numerator']
    for actual, expected in ((stats['selected_foreground_bce_numerator'], fg),
                             (stats['selected_background_bce_numerator'], bg),
                             (stats['selected_bce_numerator'], fg + bg)):
        require(math.isfinite(actual) and math.isclose(actual, expected, rel_tol=4e-6, abs_tol=1e-5),
                'Actual selected classification objective differs from the declared mask partition')


def scalar_guard():
    """Exercise mask consumption and independently differentiate the routed formula."""
    import torch
    from check_quality_focal_r61 import analytic_derivative
    z = torch.tensor([[-8., -1., .7, 4.]], dtype=torch.float64)[..., None].requires_grad_(True)
    q = torch.tensor([[0., .4, 0., 0.]], dtype=torch.float64)[..., None]
    fg = torch.tensor([[True, True, False, False]])
    maxima = {}
    for role in ('reference', 'candidate'):
        for branch in BRANCHES:
            wrapper = classification_wrapper(torch.nn.BCEWithLogitsLoss(reduction='none'), role, branch)
            try:
                wrapper(z, q)
            except ValueError:
                pass
            else:
                raise ValueError('Wrapper accepted BCE without an actual assignment')
            wrapper.assignment(None, (), {}, (None, None, q, fg, None))
            actual = wrapper(z, q)
            expected_q = torch.nn.functional.binary_cross_entropy_with_logits(z, q, reduction='none') * (z.sigmoid() - q).square()
            expected_b = torch.nn.functional.binary_cross_entropy_with_logits(z, q, reduction='none')
            expected = torch.where(fg[..., None], expected_q, expected_b * z.sigmoid()) \
                if role == 'candidate' and branch == 'one2one' else expected_q
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            derivative = torch.autograd.grad(actual.sum(), z)[0]
            analytic = analytic_derivative(z.detach(), q)
            if role == 'candidate' and branch == 'one2one':
                probability = z.detach().sigmoid()
                background_derivative = probability * (probability + (1 - probability) * expected_b.detach())
                analytic = torch.where(fg[..., None], analytic, background_derivative)
            torch.testing.assert_close(derivative, analytic, rtol=1e-12, atol=1e-12)
            require(wrapper.assigned is None and wrapper.capture is not None, 'Mask was not consumed once')
            # q=0 is explicitly foreground in the first term, and remains QFL.
            require(torch.equal(actual[fg], expected_q[fg]), 'Foreground q=0 was incorrectly treated as background')
            try:
                wrapper.assignment(None, (), {}, (None, None, q, fg, None))
            except ValueError:
                pass
            else:
                raise ValueError('Wrapper accepted a stale unconsumed classification capture')
            wrapper.capture = None
            empty_fg = torch.zeros_like(fg)
            empty_q = torch.zeros_like(q)
            wrapper.assignment(None, (), {}, (None, None, empty_q, empty_fg, None))
            empty = wrapper(z, empty_q)
            require(bool(torch.isfinite(empty).all()) and wrapper.assigned is None, 'Empty-batch mask reset failed')
            maxima[role + '/' + branch] = float((derivative - analytic).abs().max())
    torch.autograd.gradcheck(lambda logits: background_terms(logits, q, fg, 'candidate', 'one2one')[2],
                            (z,), eps=1e-6, atol=1e-6, rtol=1e-4)
    return {'status': 'passed', 'maximum_analytic_gradient_errors': maxima,
            'foreground_zero_target_preserved': True, 'mixed_and_empty_masks_consumed_once': True,
            'missing_and_stale_masks_rejected': True, 'one2many_unchanged': True,
            'double_precision_gradcheck': True, 'background_exponent_one_has_gradient': True,
            'background_exponent': {'reference_one2one': 2, 'candidate_one2one': 1,
                                    'both_one2many': 2}}


def native_guard_case(model, predictions, batch):
    import torch
    from check_quality_focal_r61 import analytic_derivative, run_with_targets
    from check_partial_classification_r51 import assert_same, same_tensor
    from quality_focal_r61 import make_criterion as existing_qfl
    historical = run_with_targets(model, existing_qfl(model, 2), predictions, batch)
    observations, criteria, results = {}, {}, {}
    for role in ('reference', 'candidate'):
        observations[role] = []
        criteria[role] = make_criterion(model, role, observations[role].append)
        results[role] = run_with_targets(model, criteria[role], predictions, batch)
    assert_same(historical, results['reference'])
    baseline, candidate = results['reference'], results['candidate']
    checks = {}
    for branch in BRANCHES:
        for left, right in zip(baseline['assigned'][branch], candidate['assigned'][branch]):
            same_tensor(left, right)
        q = candidate['classification_targets'][branch]
        same_tensor(q, baseline['classification_targets'][branch])
        fg = candidate['assigned'][branch][0]
        logits = predictions[branch]['scores'].permute(0, 2, 1).detach()
        derivative = analytic_derivative(logits, q)
        if branch == 'one2one':
            probability = logits.sigmoid()
            background_bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.zeros_like(q), reduction='none')
            background_derivative = probability * (probability + (1 - probability) * background_bce)
            derivative = torch.where(fg[..., None], derivative, background_derivative)
        native_branch = getattr(criteria['candidate'], branch)
        if native_branch.class_weights is not None:
            derivative = derivative * native_branch.class_weights
        derivative = derivative / q.sum().clamp(min=1) * native_branch.hyp.cls * len(batch['img'])
        derivative = derivative * (criteria['candidate'].o2m if branch == 'one2many' else criteria['candidate'].o2o)
        actual = candidate['gradients'][branch]['scores'].permute(0, 2, 1)
        torch.testing.assert_close(actual, derivative, rtol=7e-6, atol=5e-8)
        same_tensor(actual[fg], baseline['gradients'][branch]['scores'].permute(0, 2, 1)[fg])
        if branch == 'one2many':
            same_tensor(candidate['gradients'][branch]['scores'], baseline['gradients'][branch]['scores'])
        for key in ('boxes', 'kpts', 'kpts_sigma'):
            if key in baseline['gradients'][branch]:
                same_tensor(baseline['gradients'][branch][key], candidate['gradients'][branch][key])
        for role in criteria:
            wrapper = getattr(criteria[role], branch).bce
            require(wrapper.assigned is wrapper.capture is None, 'A criterion left a stale mask/capture')
        checks[branch] = {'foreground_anchors': int(fg.sum()), 'background_anchors': int((~fg).sum()),
            'foreground_zero_target_anchors': int((fg & (q[..., 0] == 0)).sum()),
            'maximum_analytic_gradient_error': float((actual - derivative).abs().max()),
            'assignments_and_soft_targets_bitwise_equal': True, 'foreground_score_gradients_bitwise_equal': True,
            'nonclassification_prediction_gradients_bitwise_equal': True, 'mask_consumed_once': True}
    for index in (0, 1, 2, 4, 5):
        same_tensor(baseline['loss'][index], candidate['loss'][index])
    for key in baseline['flow_gradients']:
        same_tensor(baseline['flow_gradients'][key], candidate['flow_gradients'][key])
    for role, rows in observations.items():
        for row in rows:
            verify_selected_statistics(row, role, row['branch'])
            require(math.isclose(row['classification_loss_gain_scaled'],
                                 row['selected_bce_numerator'] / row['normalizer'] * row['classification_gain'],
                                 rel_tol=4e-6, abs_tol=1e-6), 'Native denominator or gain changed')
    for a, b in zip(observations['reference'], observations['candidate']):
        require(all(a[key] == b[key] for key in ('normalizer', 'original_target_score_sum', 'classification_gain')),
                'Native normalization changed between arms')
    return {'existing_QFL_baseline_bitwise_equal': True, 'nonclassification_losses_bitwise_equal': True,
            'RLE_flow_gradients_bitwise_equal': True, 'branches': checks, 'observations': observations}, candidate


def run_guard(root, inputs, archive, output):
    """Bounded CPU native graphs, zero optimizer steps; no accuracy claim."""
    from copy import deepcopy
    import platform
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from check_partial_classification_r51 import make_batch, assert_same, same_tensor, INITIALIZER_SHA, PR137_SHA
    from quality_focal_r61 import make_criterion as existing_qfl
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    require(not Path(output).exists(), 'Existing guard receipt preserved')
    native = verify_native_sources()
    weights = Path(inputs) / 'weights/cassette_lower_epoch173.pt'
    require(sha(weights) == INITIALIZER_SHA, 'Wrong initializer')
    torch.set_num_threads(2)
    torch.manual_seed(46)
    scalar = scalar_guard()
    model = YOLO(weights).model.float().train().requires_grad_(True)
    model.args = get_cfg(overrides={'epochs': 30, 'batch': 4, 'imgsz': 1280})
    batch, sources = make_batch(root, inputs, archive)
    with torch.no_grad():
        predictions = model(batch['img'])
    mixed, original = native_guard_case(model, predictions, batch)
    empty_batch = {**batch, **{key: batch[key][:0] for key in ('batch_idx', 'cls', 'bboxes', 'keypoints')}}
    empty, _ = native_guard_case(model, predictions, empty_batch)
    previous = getattr(model, 'class_weights', None)
    model.class_weights = torch.tensor([1.7])
    weighted, _ = native_guard_case(model, predictions, batch)
    model.class_weights = previous
    missing = {**batch, 'keypoints': batch['keypoints'].clone()}
    absent = missing['keypoints'][..., 2] == 0
    require(bool(absent.any()), 'No unavailable corner in guard')
    missing['keypoints'][..., :2][absent] = .37
    mutation, mutated = native_guard_case(model, predictions, missing)
    assert_same(original, mutated)
    # Full network equality for the new baseline against the established QFL objective.
    state = deepcopy(model.state_dict())
    full = []
    for builder in (lambda: existing_qfl(model, 2), lambda: make_criterion(model, 'reference')):
        model.load_state_dict(state)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(46)
        loss, _ = builder()(model(batch['img']), batch)
        loss.sum().backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
        require(all(bool(torch.isfinite(g).all()) for g in grads.values()), 'Nonfinite full-model gradient')
        full.append((loss.detach().clone(), grads))
    same_tensor(full[0][0], full[1][0])
    require(set(full[0][1]) == set(full[1][1]), 'Full-model gradient membership differs')
    for key in full[0][1]:
        same_tensor(full[0][1][key], full[1][1][key])
    schedules = []
    for criterion in (existing_qfl(model, 2), make_criterion(model, 'reference'), make_criterion(model, 'candidate')):
        schedule = []
        for _ in range(30):
            schedule.append([criterion.updates, criterion.o2m, criterion.o2o])
            criterion.update()
        schedules.append(schedule)
    require(schedules[0] == schedules[1] == schedules[2], 'Native branch schedule differs')
    source_names = ('one2one_background_r95.py', 'quality_focal_r61.py', 'check_quality_focal_r61.py',
                    'check_partial_classification_r51.py', 'partial_classification_r51.py')
    receipt = {'schema': 'one2one-background-r95-guard-v1', 'status': 'passed', 'optimizer_updates': 0,
        'runtime': {'python': platform.python_version(), 'torch': torch.__version__, 'device': 'cpu'},
        'initializer_sha256': INITIALIZER_SHA, 'dataset_archive_sha256': PR137_SHA,
        'native_sources_sha256': native, 'loss_weighting_spec_sha256': digest_json(SPEC),
        'criterion_contract': CRITERION_CONTRACT, 'source_sha256': {name: sha(Path(root) / 'scripts' / name) for name in source_names},
        'real_training_sources': sources, 'guard_input_shape': list(batch['img'].shape),
        'guard_scope': 'Two training photos resized to 320x192 and a synthetic blank; native TRAIN graphs, zero optimizer steps; not production accuracy.',
        'scalar': scalar, 'mixed_real_batch': mixed, 'empty_batch': empty, 'class_weighted': weighted,
        'unavailable_coordinate_mutation': mutation, 'unavailable_coordinates_unchanged': True,
        'full_network_existing_QFL_baseline_bitwise_equal': True, 'full_network_parameter_gradients': len(full[0][1]),
        'native_branch_schedule_bitwise_equal': True, 'native_branch_schedule': schedules[0]}
    verify_guard(receipt)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return receipt


def verify_guard(receipt):
    require(receipt['schema'] == 'one2one-background-r95-guard-v1' and receipt['status'] == 'passed'
            and receipt['optimizer_updates'] == 0 and receipt['runtime']['device'] == 'cpu'
            and receipt['native_sources_sha256'] == NATIVE_SOURCE_HASHES
            and receipt['loss_weighting_spec_sha256'] == digest_json(SPEC)
            and receipt['criterion_contract'] == CRITERION_CONTRACT, 'Native guard identity differs')
    require(receipt['scalar']['status'] == 'passed'
            and all(receipt['scalar'][key] is True for key in ('foreground_zero_target_preserved',
                'mixed_and_empty_masks_consumed_once', 'missing_and_stale_masks_rejected',
                'one2many_unchanged', 'double_precision_gradcheck', 'background_exponent_one_has_gradient'))
            and receipt['scalar']['background_exponent'] == {'reference_one2one': 2, 'candidate_one2one': 1,
                                                            'both_one2many': 2},
            'Scalar routing/gradient guard incomplete')
    require(receipt['full_network_existing_QFL_baseline_bitwise_equal'] is True
            and receipt['full_network_parameter_gradients'] > 0
            and receipt['unavailable_coordinates_unchanged'] is True
            and receipt['native_branch_schedule_bitwise_equal'] is True
            and len(receipt['native_branch_schedule']) == 30, 'Native full-network or schedule guard incomplete')
    for case in ('mixed_real_batch', 'empty_batch', 'class_weighted', 'unavailable_coordinate_mutation'):
        row = receipt[case]
        require(all(row[key] is True for key in ('existing_QFL_baseline_bitwise_equal',
                    'nonclassification_losses_bitwise_equal', 'RLE_flow_gradients_bitwise_equal')),
                'Native graph invariants failed')
        require(set(row['branches']) == set(BRANCHES), 'Guard lacks both native branches')
        for branch in BRANCHES:
            item = row['branches'][branch]
            require(math.isfinite(item['maximum_analytic_gradient_error']) and item['maximum_analytic_gradient_error'] >= 0
                    and all(item[key] is True for key in ('assignments_and_soft_targets_bitwise_equal',
                        'foreground_score_gradients_bitwise_equal', 'nonclassification_prediction_gradients_bitwise_equal',
                        'mask_consumed_once')), 'Native graph differentiation guard failed')
        for role, stats in row['observations'].items():
            require(role in ('reference', 'candidate') and len(stats) == 2, 'Guard objective routes differ')
            for item in stats:
                verify_selected_statistics(item, role, item['branch'])
    return receipt
