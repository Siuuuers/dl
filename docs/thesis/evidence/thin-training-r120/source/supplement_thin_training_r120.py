#!/usr/bin/env python3
"""Post-outcome retained-array decomposition of R120 classification normalization.

No detector/native criterion is imported or called. This is an explicitly
post-outcome numerical explanation, not an additional experimental condition.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.abc
import json
from pathlib import Path
import sys

class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Native/model imports forbidden')
sys.meta_path.insert(0, NoModels())
import numpy as np


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def capture(root, entry):
    archives = []
    for path_key, hash_key in [('native_file', 'native_file_sha256'), ('alternative_delta_file', 'alternative_delta_file_sha256')]:
        path = root / entry[path_key]
        need(sha(path) == entry[hash_key], 'Original array archive changed')
        with np.load(path, allow_pickle=False) as z:
            archives.append({key: z[key].copy() for key in z.files})
    conditions = {'native_pose': archives[0], 'single_corner_ciou': {**archives[0], **archives[1]}}
    for name, arrays in conditions.items():
        need(set(arrays) == set(entry['conditions'][name]), 'Reconstructed array keys differ')
        for key, raw in arrays.items():
            value = np.ascontiguousarray(raw)
            descriptor = {'dtype': str(value.dtype), 'shape': list(value.shape), 'sha256': hashlib.sha256(value.tobytes()).hexdigest()}
            need(descriptor == entry['conditions'][name][key], 'Reconstructed array descriptor differs')
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence
    reviewed = read(root / 'review/saved-array-review.json')
    need(reviewed['passed'], 'Independent array review must pass first')
    manifest = read(root / 'array-manifest.json')
    results = read(root / 'results.json')
    cases = {(case['role'], case['batch_index']): case for case in results['results']}
    empty_records, control_records = [], []
    for entry in manifest['cases']:
        role, index = entry['role'], entry['batch_index']
        case = cases[(role, index)]
        arrays = capture(root, entry)
        pairs = {}
        for condition, values in arrays.items():
            for head, weight in [('one2many', .1), ('one2one', .9)]:
                v = {key.split('/', 1)[1]: value for key, value in values.items() if key.startswith(head + '/')}
                q = v['q'][..., 0].astype(float)
                p = v['input_0'][..., 0].astype(float)
                logits = v['raw_scores'][:, 0, :].astype(float)
                terms = (np.logaddexp(0., logits) - q * logits) * (p - q) ** 2
                denominator = float(v['q_normalizer_torch_fp32'])
                gain = float(v['config_loss_gain_cls'])
                batch_size = len(q)
                scale = gain * batch_size / denominator
                reconstructed = float(terms.sum()) * scale
                reported = case['losses'][condition][head][3]
                need(np.isclose(reconstructed, reported, atol=2e-6, rtol=2e-5), 'Full native classification component differs')
                for empty in case['empty_images']:
                    image_index = empty['batch_image_index']
                    need(not v['fg'][image_index].any() and not q[image_index].any(), 'Empty image has an assigned target')
                    key = ('empty', head, empty['image'])
                    pairs.setdefault(key, {})[condition] = {'numerator_float64': float(terms[image_index].sum()),
                        'denominator_torch_fp32': denominator, 'branch_classification_contribution_float64': float(terms[image_index].sum()) * scale,
                        'weighted_classification_contribution_float64': float(terms[image_index].sum()) * scale * weight,
                        'mask_p_q_logits_sha256': [content(v['fg'][image_index]), content(v['input_0'][image_index]), content(v['q'][image_index]), content(v['raw_scores'][image_index])],
                        'anchors': q.shape[1], 'assigned_targets': 0, 'q_sum': 0.}
                if head == 'one2one':
                    known = (v['input_gt_kpts'][..., 2] > 0).sum(-1)
                    assigned_known = known[np.arange(len(q))[:, None], v['owner']]
                    for group in (0, 2):
                        mask = v['fg'].astype(bool) & (assigned_known == group)
                        key = ('control', head, group)
                        pairs.setdefault(key, {})[condition] = {'assigned_anchors': int(mask.sum()), 'numerator_float64': float(terms[mask].sum()),
                            'denominator_torch_fp32': denominator, 'branch_classification_contribution_float64': float(terms[mask].sum()) * scale,
                            'weighted_classification_contribution_float64': float(terms[mask].sum()) * scale * weight,
                            'mask_p_q_logits_sha256': [content(mask), content(p[mask]), content(q[mask]), content(logits[mask])]}
        for (kind, head, identity), values in pairs.items():
            a, b = values['native_pose'], values['single_corner_ciou']
            record = {'role': role, 'batch_index': index, 'head': head, 'image' if kind == 'empty' else 'known_corners': identity,
                **values, 'mask_probabilities_targets_logits_identical': a['mask_p_q_logits_sha256'] == b['mask_p_q_logits_sha256'],
                'numerator_exactly_equal': a['numerator_float64'] == b['numerator_float64'],
                'normalization_ratio_alternative_to_native': a['denominator_torch_fp32'] / b['denominator_torch_fp32'],
                'weighted_classification_contribution_delta': b['weighted_classification_contribution_float64'] - a['weighted_classification_contribution_float64']}
            (empty_records if kind == 'empty' else control_records).append(record)
    need(len(empty_records) == 8 and len(control_records) == 28, 'Expected empty/control decomposition coverage differs')
    need(all(row['mask_probabilities_targets_logits_identical'] and row['numerator_exactly_equal'] for row in empty_records + control_records), 'Claimed unchanged subset was not numerically unchanged')
    output = root / 'review/normalization-supplement.json'
    need(not output.exists(), 'Existing supplement preserved')
    result = {'schema': 'r120-post-outcome-normalization-supplement-v1', 'status': 'passed', 'prepared_after_producer_results': True,
        'script_sha256': sha(__file__), 'producer_receipt_sha256': sha(root / 'receipt.json'), 'independent_review_sha256': sha(root / 'review/saved-array-review.json'),
        'array_manifest_sha256': sha(root / 'array-manifest.json'), 'empty_image_records': empty_records, 'unchanged_foreground_control_records': control_records,
        'maximum_one2one_rescaling_ratio': max(row['normalization_ratio_alternative_to_native'] for row in control_records),
        'minimum_one2one_rescaling_ratio': min(row['normalization_ratio_alternative_to_native'] for row in control_records),
        'empty_one2one_rescaling_ratios': {row['role'] + '/' + row['image']: row['normalization_ratio_alternative_to_native'] for row in empty_records if row['head'] == 'one2one'},
        'model_imports': [], 'model_calls': 0, 'native_criterion_calls': 0, 'assignment_calls': 0, 'optimizer_updates': 0,
        'limitations': ['Per-image/group contributions use independently computed float64 QFL numerators with captured native FP32 normalizers; they are not separately captured native per-image reductions.',
            'Full branch classification arithmetic is checked against native loss with the original frozen tolerances.',
            'This decomposition was prepared after the result; it explains existing conditions and adds no treatment, parameter sweep, training step or recognition evaluation.']}
    need(not any(key.split('.')[0] in {'torch', 'torchvision', 'ultralytics'} for key in sys.modules), 'Prohibited import occurred')
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'passed': True, 'empty_image_records': len(empty_records), 'control_records': len(control_records),
        'maximum_rescaling_ratio': result['maximum_one2one_rescaling_ratio'], 'minimum_rescaling_ratio': result['minimum_one2one_rescaling_ratio'],
        'empty_ratios': result['empty_one2one_rescaling_ratios']}, indent=2))


if __name__ == '__main__':
    main()
