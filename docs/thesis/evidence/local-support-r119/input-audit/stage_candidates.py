#!/usr/bin/env python3
"""Reproduce known input counts and stage original predictions without labels.

This is input preparation, not a fresh optical-flow or recognition experiment.
The population and named ORB observations were inspected before this source was
written, and are explicitly declared as prior knowledge in the input freeze.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.abc
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True


class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Model import prohibited in label-free input preparation')


sys.meta_path.insert(0, NoModels())
import numpy as np

MODEL_SHA = '8f80e4ed6746f1dd2e7d23b524954f04c548c98cd8a999e6015861ab3b23222f'
RETURN_COMMIT = 'b8afadf45667d936866471ad812a8bdc502f7b69'
R118 = 'docs/thesis/evidence/temporal-support-r118'
EXPECTED = {
    'evidence': {
        'evaluation/native-stage-arrays.npz': '4a29fb16fabdf33aac58dcd81368863da7055b6f42a81158407fed5b7517daeb',
        'evaluation/traces.json': '29dd0804379e4a970ff9114184e26151e363cfcfc2aef92f6dd5f678ddee8d5f',
        'evaluation/summary.json': 'e3934b7f7e6481d4222032754fa1b49ffcf1c6b29ca88ce5f58e0c5508743476',
    },
    'repo': {
        R118 + '/cutoff/details.json.gz': '77f1afe41164c7a70eb7b02cb72e4aa6312f86cd519a2e02401508d008558816',
        R118 + '/neighbor/registration/new_000058--new_000057.json': '1d12b9676ef5fcf671c81f145e17f8de237c1b09c0bf4451f1cf60dd8c86cf47',
        R118 + '/neighbor/registration/new_000008--new_000007.json': '9c25449c1ef0fa42922def0a6f31a88b26f14d4cc204c855ffc7d08da627a01e',
    },
}
PREDICTION_KEYS = {'bbox_xyxy', 'class_id', 'confidence', 'keypoints'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def write(path, value):
    path = Path(path)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    data = gzip.compress(data, mtime=0) if path.suffix == '.gz' else data
    if path.exists():
        assert path.read_bytes() == data, 'Preserve differing artifact: ' + str(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def mapped(row):
    x = [np.float32(v) for v in row]
    for j in (1, 3, 7, 10):
        x[j] = np.float32(x[j] - np.float32(8))
    for j in (0, 2, 6, 9):
        x[j] = max(np.float32(0), min(np.float32(1280), x[j]))
    for j in (1, 3, 7, 10):
        x[j] = max(np.float32(0), min(np.float32(720), x[j]))
    return {'bbox_xyxy': [float(v) for v in x[:4]], 'class_id': int(x[5]),
            'confidence': float(x[4]),
            'keypoints': [[float(v) for v in x[6:9]], [float(v) for v in x[9:12]]]}


def positive_area(row):
    box = row['bbox_xyxy']
    return box[2] > box[0] and box[3] > box[1]


def pack(records, anchors, pool_indices):
    assert len(records) == len(anchors) and len(anchors) == len(set(anchors))
    rows = []
    for anchor, prediction in zip(anchors, records):
        assert set(prediction) == PREDICTION_KEYS
        assert prediction['class_id'] == 0
        assert all(math.isfinite(float(v)) for v in prediction['bbox_xyxy'])
        rows.append({'anchor_id': int(anchor), 'pool_index': pool_indices[anchor], **prediction})
    return rows


def inspect_orb(repo, image, previous, anchors, images):
    source = R118 + f'/neighbor/registration/{image}--{previous}.json'
    registration = read(repo / source)
    rows = []
    for anchor in anchors:
        candidate = next(p for p in images[image]['native_lower'] if p['anchor_id'] == anchor)
        box = candidate['bbox_xyxy']
        subsets = {}
        for margin in (0, 40):
            selected = [m for m in registration['matches']
                if box[0] - margin <= m['source_xy'][0] <= box[2] + margin
                and box[1] - margin <= m['source_xy'][1] <= box[3] + margin]
            subsets[str(margin)] = {'mutual_count': len(selected),
                'global_ransac_inlier_count': sum(m['ransac_inlier'] for m in selected),
                'matches': [{'source_xy': m['source_xy'], 'target_xy': m['target_xy'],
                             'global_ransac_inlier': m['ransac_inlier']} for m in selected]}
        rows.append({'image_id': image, 'previous_image_id': previous, 'anchor_id': anchor,
                     'bbox_xyxy': box, 'predicted_keypoints': candidate['keypoints'],
                     'context_margin_px': subsets, 'physical_identity': None})
    return {'registration_file': source, 'registration_sha256': sha(repo / source),
            'selection': 'Previously inspected competing anchors; retrospective saved-match audit.',
            'candidates': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit_dir = args.output / 'input-audit'
    audit_dir.mkdir(parents=True, exist_ok=True)
    for scope, paths in EXPECTED.items():
        for relative, expected in paths.items():
            assert sha(getattr(args, scope) / relative) == expected, relative
    freeze_path = audit_dir / 'input-freeze.json'
    freeze = {'schema': 'r119-label-free-input-freeze-v1',
        'frozen_utc': read(freeze_path)['frozen_utc'] if freeze_path.exists() else datetime.now(timezone.utc).isoformat(),
        'freeze_scope': 'Input/source integrity for reproducing already-known input observations, before future local LK work.',
        'known_before_local_flow_protocol_freeze': {
            'native_over_025': 771, 'native_over_010': 1253, 'final_over_025': 671,
            'additional_weak_native': 482, 'zero_area_lower_native': 6,
            'all_over_010_dense_candidates_inside_stored_top300': True,
            'largest_score_outside_any_pool': 0.03360351547598839,
            'saved_orb_image058_to057': 'Neither A9687 nor A9527 has a mutual match inside the box or its40px context.',
            'saved_orb_image008_to007': 'A239 and A14759 share the same sole mutual match, rejected by global RANSAC.',
            'not_blinded': True},
        'input_sha256': EXPECTED, 'source_sha256': sha(__file__),
        'model_sha256': MODEL_SHA, 'native_score_cutoffs': [0.25, 0.10],
        'candidate_selection_uses_labels_or_evaluation': False,
        'new_optical_flow_calls': 0, 'new_detector_calls': 0, 'new_training_runs': 0}
    write(freeze_path, freeze)

    original = read(args.repo / R118 / 'cutoff/details.json.gz')
    # Explicit allowlist: never access the saved evaluation or any reference data.
    low = {key: original['lower_010'][key] for key in ('native_predictions', 'native_anchor_ids')}
    high = {key: original['baseline_025'][key] for key in
            ('native_predictions', 'native_anchor_ids', 'predictions', 'final_anchor_ids')}
    del original
    model_sha = read(args.evidence / 'evaluation/summary.json')['model_sha256']['candidate']
    assert model_sha == MODEL_SHA
    traces = {t['image_id']: t for t in read(args.evidence / 'evaluation/traces.json')
              if t['role'] == 'candidate' and t['head'] == 'one2one'}
    names = sorted(low['native_predictions'])
    assert len(names) == 20 and set(names) == set(traces)
    assert all(set(source) == set(names) for source in [low['native_anchor_ids'], *high.values()])
    images, audit_rows = {}, []
    with np.load(args.evidence / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as arrays:
        for image in names:
            prefix = 'candidate/one2one/' + image
            pool = arrays[prefix + '/pool_anchor_ids']
            stage = arrays[prefix + '/stage_input']
            decoded = arrays[prefix + '/decoded']
            assert pool.shape == (300,) and len(set(pool.tolist())) == 300
            assert stage.shape == (1, 300, 12) and stage.dtype == np.float32
            assert decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32
            assert hashlib.sha256(decoded.tobytes()).hexdigest() == traces[image]['full_decoded_sha256']
            index = {int(anchor): i for i, anchor in enumerate(pool)}
            counts = {}
            for label, threshold, source in [('high', .25, high), ('lower', .10, low)]:
                keep = [i for i, row in enumerate(stage[0]) if row[4] > np.float32(threshold)]
                assert [int(pool[i]) for i in keep] == source['native_anchor_ids'][image]
                assert [mapped(stage[0, i]) for i in keep] == source['native_predictions'][image]
                dense_count = int((decoded[0, 4] > np.float32(threshold)).sum())
                assert dense_count == len(keep)
                counts[label] = len(keep)
            for i, anchor in enumerate(pool.tolist()):
                expected_row = [decoded[0, c, anchor] for c in range(5)] + [np.float32(0)] + [decoded[0, c, anchor] for c in range(5, 11)]
                assert np.array_equal(stage[0, i], np.asarray(expected_row, dtype=np.float32))
            low_rows = pack(low['native_predictions'][image], low['native_anchor_ids'][image], index)
            high_rows = pack(high['native_predictions'][image], high['native_anchor_ids'][image], index)
            final_rows = pack(high['predictions'][image], high['final_anchor_ids'][image], index)
            high_lookup = {r['anchor_id']: r for r in high_rows}
            assert all(high_lookup[r['anchor_id']] == r for r in final_rows)
            previous = f'new_{int(image[-6:])-1:06d}'
            previous = previous if previous in names else None
            images[image] = {'image_sha256': traces[image]['image_sha256'], 'width': 1280, 'height': 720,
                'pool_size': 300, 'previous_numeric_image_id': previous,
                'native_lower': low_rows, 'native_high': high_rows, 'final_high': final_rows}
            outside_max = float(np.delete(decoded[0, 4], pool).max())
            assert outside_max <= float(decoded[0, 4, pool].min())
            audit_rows.append({'image_id': image, 'native_over_025': counts['high'],
                'native_over_010': counts['lower'], 'final_over_025': len(final_rows),
                'additional_weak_native': counts['lower'] - counts['high'],
                'zero_area_lower_native_anchors': [r['anchor_id'] for r in low_rows if not positive_area(r)],
                'largest_score_outside_pool': outside_max, 'pool_indices_preserved': True,
                'native_pool_order_preserved': True, 'exact_original_native_records': True})
    pairs = [[data['previous_numeric_image_id'], image] for image, data in images.items()
             if data['previous_numeric_image_id'] is not None]
    counts = {'images': len(images), 'native_lower': sum(len(v['native_lower']) for v in images.values()),
        'native_high': sum(len(v['native_high']) for v in images.values()),
        'final_high': sum(len(v['final_high']) for v in images.values()),
        'positive_area_native_lower': sum(positive_area(p) for v in images.values() for p in v['native_lower']),
        'stored_pool_slots': 20 * 300, 'dense_slots': 20 * 19320, 'previous_numeric_pairs': len(pairs)}
    assert counts == {'images': 20, 'native_lower': 1253, 'native_high': 771, 'final_high': 671,
        'positive_area_native_lower': 1247, 'stored_pool_slots': 6000, 'dense_slots': 386400, 'previous_numeric_pairs': 16}
    staged = {'schema': 'r119-label-free-candidates-v1',
        'provenance': {'return_commit': RETURN_COMMIT, 'model_sha256': MODEL_SHA, 'head': 'candidate/one2one',
            'cutoff_details_sha256': EXPECTED['repo'][R118 + '/cutoff/details.json.gz'],
            'native_stage_archive_sha256': EXPECTED['evidence']['evaluation/native-stage-arrays.npz'],
            'native_trace_sha256': EXPECTED['evidence']['evaluation/traces.json'],
            'model_metadata_sha256': EXPECTED['evidence']['evaluation/summary.json'],
            'staging_source_sha256': sha(__file__),
            'coordinate_mapping': 'Original FP32 y minus8, x clipped0..1280, y clipped0..720; zero-area records retained.',
            'native_lower_cutoff_strictly_greater_than': .10,
            'native_high_cutoff_strictly_greater_than': .25,
            'final_high_suppression_iou_strictly_greater_than': .50,
            'anchor_semantics': 'Dense neural index within this image; not a physical-object identity.'},
        'counts': counts, 'images': images, 'previous_numeric_pairs': pairs}
    # The only data fields in a candidate are provenance indices and original predictions.
    allowed_row = PREDICTION_KEYS | {'anchor_id', 'pool_index'}
    assert all(set(p) == allowed_row for v in images.values() for k in ('native_lower', 'native_high', 'final_high') for p in v[k])
    candidate_path = args.output / 'inputs/candidates.json.gz'
    write(candidate_path, staged)
    previous_current = {'current_native_lower': sum(len(images[t]['native_lower']) for _, t in pairs),
        'current_native_high': sum(len(images[t]['native_high']) for _, t in pairs),
        'current_positive_area_lower': sum(positive_area(p) for _, t in pairs for p in images[t]['native_lower']),
        'previous_native_high': sum(len(images[s]['native_high']) for s, _ in pairs),
        'previous_final_high': sum(len(images[s]['final_high']) for s, _ in pairs)}
    audit = {'schema': 'r119-candidate-input-audit-v1', 'input_freeze_sha256': sha(freeze_path),
        'candidate_file_sha256': sha(candidate_path), 'candidate_file_bytes': candidate_path.stat().st_size,
        'counts': counts, 'per_image': audit_rows,
        'native_high_empty_images': [i for i, v in images.items() if not v['native_high']],
        'native_lower_empty_images': [i for i, v in images.items() if not v['native_lower']],
        'unavailable_previous_images': [i for i, v in images.items() if v['previous_numeric_image_id'] is None],
        'paired_cohort_counts': previous_current, 'previous_numeric_pairs': pairs,
        'largest_score_outside_all_pools': max(r['largest_score_outside_pool'] for r in audit_rows),
        'named_saved_orb_audits': [inspect_orb(args.repo, 'new_000058', 'new_000057', [9687, 9527], images),
                                 inspect_orb(args.repo, 'new_000008', 'new_000007', [239, 14759], images)],
        'prior_outcome_knowledge_predates_future_local_flow_freeze': True,
        'original_output_bytes_and_pool_order_preserved': True,
        'staged_candidate_rows_contain_only_allowed_prediction_fields': True,
        'known_corner_labels_or_reference_geometry_staged': False,
        'candidate_selection_uses_labels_or_evaluation': False,
        'new_optical_flow_calls': 0, 'new_detector_calls': 0, 'new_training_runs': 0,
        'limits': ['Numeric adjacency does not establish recording identity or elapsed time.',
                   'Saved ORB support is retrospective and does not certify physical correspondence.',
                   'Six zero-area candidate records remain present for explicit downstream accounting.',
                   'This input reproduction makes no recognition or local-flow performance claim.']}
    write(audit_dir / 'audit.json', audit)
    print(json.dumps({'counts': counts, 'candidate_path': str(candidate_path),
        'candidate_sha256': sha(candidate_path), 'staging_source_sha256': sha(__file__),
        'input_freeze_sha256': sha(freeze_path)}, indent=2))


if __name__ == '__main__':
    main()
