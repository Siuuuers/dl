#!/usr/bin/env python3
"""Freeze the next thin-front design from saved TRAIN metadata; no native imports."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True,
                        help='Restored R116 TRAIN assignment evidence with dataset/images and dataset/labels.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    SOURCE, OUT, REPO = args.source.resolve(), args.output.resolve(), args.repo.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    v = read(SOURCE / 'input-validation.json')
    g = read(SOURCE / 'geometry-coverage.json')
    p = read(SOURCE / 'protocol.json')
    rows = g['thin_source_inventory']['rows']
    assert len(rows) == 10 and sum(r['survives_as_one_known_target'] for r in rows) == 8
    src = {r['id']: r for r in v['source_images_and_labels']}
    observations = {r['image']: r for r in v['augmentation_audit']}
    native_names = ['data/augment.py', 'data/base.py', 'utils/ops.py', 'utils/instance.py']
    native = {}
    for name in native_names:
        desc = p['sources']['native/' + name]
        assert sha(desc['path']) == desc['sha256'], name
        native[name] = desc
    images, thin = [], []
    for name in g['thin_source_inventory']['images']:
        item, obs = src[name], observations[name]
        image = SOURCE / 'dataset' / item['image']
        label = SOURCE / 'dataset' / item['label']
        assert sha(image) == item['image_sha256'] and sha(label) == item['label_sha256']
        with Image.open(image) as im:
            w, h = im.size
        assert (w, h) == (1280, 720)
        values = np.array([list(map(float, r.split())) for r in label.read_text().splitlines()], dtype=np.float32)
        n = len(values)
        matrix = np.array(obs['affine_matrix'], dtype=np.float32)
        # The pinned TRAIN pipeline has no LetterBox before RandomPerspective.
        # Source 1280x720 is already imgsz 1280. Its saved matrix maps directly
        # to the rectangular 1280x736 output. No extra 8px padding is inserted.
        center, half = values[:, 1:3], values[:, 3:5] / 2
        box = np.concatenate((center - half, center + half), axis=1)
        box *= np.array([w, h, w, h], dtype=np.float32)
        corners = np.ones((4 * n, 3), dtype=np.float32)
        corners[:, :2] = box[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(4 * n, 2)
        transformed = (corners @ matrix.T)[:, :2].reshape(n, 4, 2)
        preclip = np.concatenate((transformed.min(axis=1), transformed.max(axis=1)), axis=1)
        clipped = preclip.copy()
        width, height = obs['output_size']
        clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, width)
        clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, height)
        scaled = box * np.float32(obs['scale'])
        old_wh, new_wh = scaled[:, 2:] - scaled[:, :2], clipped[:, 2:] - clipped[:, :2]
        w1, h1 = old_wh.T
        w2, h2 = new_wh.T
        area_ratio = w2 * h2 / (w1 * h1 + 1e-16)
        aspect = np.maximum(w2 / (h2 + 1e-16), h2 / (w2 + 1e-16))
        keep = (w2 > 2) & (h2 > 2) & (area_ratio > .10) & (aspect < 100)
        k = values[:, 5:].reshape(n, 2, 3).copy()
        k[:, :, :2] *= np.array([w, h], dtype=np.float32)
        points = np.ones((2 * n, 3), dtype=np.float32)
        points[:, :2] = k[:, :, :2].reshape(2 * n, 2)
        tk = (points @ matrix.T)[:, :2].reshape(n, 2, 2)
        vis = k[:, :, 2].copy()
        outside = (tk[:, :, 0] < 0) | (tk[:, :, 1] < 0) | (tk[:, :, 0] > width) | (tk[:, :, 1] > height)
        vis[outside] = 0
        assert np.array_equal(np.flatnonzero(keep), obs['retained_source_rows_zero_based']), name + ' retention'
        assert np.array_equal(vis, obs['affine_visibility_all_source_rows']), name + ' visibility'
        assert np.array_equal(k[:, :, 2], obs['source_visibility']), name + ' source visibility'
        images.append({'image': name, 'image_sha256': item['image_sha256'], 'label_sha256': item['label_sha256'],
                       'source_rows': n, 'retained_rows': int(keep.sum()), 'all_retention_flags_match': True,
                       'all_corner_visibility_values_match': True})
        for row in (r for r in rows if r['image'] == name):
            i = row['source_row_zero_based']
            assert bool(keep[i]) == row['survives_native_affine']
            known_indices = np.flatnonzero(k[i, :, 2] > 0)
            thin.append({**row, 'source_bbox_xyxy': box[i].tolist(),
                         'affine_matrix': obs['affine_matrix'], 'scale': obs['scale'],
                         'output_size_wh': obs['output_size'],
                         'reconstructed_bbox_before_clipping': preclip[i].tolist(),
                         'reconstructed_bbox_after_clipping': clipped[i].tolist(),
                         'reconstructed_preflip_min_side_px': float(min(new_wh[i])),
                         'known_source_corner_indices': known_indices.tolist(),
                         'reconstructed_known_corner_xy_before_clipping': tk[i, known_indices].tolist(),
                         'reconstructed_area_ratio': float(area_ratio[i]),
                         'reconstructed_filter_flags': {'width_above_2': bool(w2[i] > 2),
                            'height_above_2': bool(h2[i] > 2), 'area_ratio_above_point1': bool(area_ratio[i] > .1),
                            'aspect_below_100': bool(aspect[i] < 100)},
                         'drop_interpretation': None if keep[i] else 'Entire affine box and known source corner are above y=0; clipped box has zero height. No evidence that the native retention threshold wrongly removed a visible front.'})
    thin.sort(key=lambda r: (r['image'], r['source_row_zero_based']))
    audit = {'schema': 'r117-saved-thin-augmentation-audit-v1', 'status': 'passed',
             'method': 'Independent NumPy arithmetic on source labels and saved affine matrices; no Ultralytics, Torch, loader, detector, or assigner imported or called.',
             'coordinate_contract': 'Raw 1280x720 inputs, unchanged longest-side resize, no pre-affine LetterBox in pinned TRAIN transform; matrix directly targets 1280x736. Horizontal flip can change positions but preserves retained-row counts and widths/heights.',
             'inputs': {'r116_input_validation_sha256': sha(SOURCE / 'input-validation.json'),
                        'r116_geometry_coverage_sha256': sha(SOURCE / 'geometry-coverage.json'),
                        'r116_protocol_sha256': sha(SOURCE / 'protocol.json'), 'native_source_files': native},
             'reconstructed_source_rows': sum(r['source_rows'] for r in images),
             'reconstructed_retained_rows': sum(r['retained_rows'] for r in images),
             'image_checks': images, 'thin_source_rows': thin,
             'limitations': ['Logged retention/visibility values are direct evidence; coordinate extents here are reconstructed from saved matrices, not separately logged native arrays.',
                            'No image interpolation, color augmentation, or horizontal flip is replayed. Final model tensors must still be regenerated and match their recorded hashes before any forward.',
                            'This single seeded pass does not estimate drop rates over epochs or other seeds.'],
             'model_forwards': 0, 'native_assignment_calls': 0, 'optimizer_updates': 0}
    save(OUT / 'augmentation-audit.json', audit)
    batch_indices = sorted({r['traced_pass_batch_index'] for r in thin if r['survives_as_one_known_target']})
    assert batch_indices == [3, 10, 16, 19, 20, 21, 29]
    batches = [r for r in v['native_loader_pass'] if r['batch_index'] in batch_indices]
    assert all(len(r['image_ids']) == 4 for r in batches)
    groups = [sum(b['known_corner_counts'][i] for b in batches) for i in range(3)]
    assert groups == [26, 112, 769]
    source_inputs = [{k: src[im][k] for k in ['id', 'image', 'image_sha256', 'label', 'label_sha256']}
                     for batch in batches for im in batch['image_ids']]
    protocol = {
      'schema': 'r117-thin-front-train-protocol-v1',
      'status': 'design_frozen_not_executed_runner_and_tensor_materialization_pending',
      'question': 'On actual thin one-known TRAIN fronts under the already traced native augmentation pass, does CIoU-only one2one assignment select more suitable existing box candidates, and what collateral target/loss effects occur?',
      'selection_history': 'The <=12px source definition was proposed after the R116 broad-cohort outcome revealed a thin-front coverage gap. These 7 batches have not been forwarded in R116. This is a prospective mechanism follow-up, not an independently held-out validation study.',
      'source_cohort': {'rule': 'All corrected TRAIN fronts with exactly one visibility > 0 source corner and min(original-image width, height) <= 12px.',
                        'targets': 10, 'images': 9, 'retained_one_known_targets': 8, 'dropped_targets': 2,
                        'rows': [{k: r[k] for k in ['source_id', 'image', 'source_line_one_based', 'source_row_zero_based', 'traced_pass_batch_index', 'traced_pass_image_index', 'retained_target_row_zero_based', 'survives_native_affine', 'survives_as_one_known_target']} for r in thin]},
      'selection_rule': 'Reuse every full native batch containing any of the 8 retained source-cohort rows in the frozen R116 seed-46 pass. Keep all four original images and every retained target, unchanged order. Batch 31 contains only a dropped cohort row; audit its geometry without a detector call. Batch 29 also contains a dropped source row, which remains excluded exactly as native augmentation prescribed.',
      'selected_batches': batches, 'selected_source_inputs': source_inputs,
      'selected_population': {'batches': 7, 'images_per_role': 28, 'retained_targets_per_role': 907,
          'known_corner_counts_per_role': {'zero': 26, 'one': 112, 'two': 769},
          'thin_one_known_primary': 8, 'other_one_known_secondary': 104,
          'empty_images': ['new_000136', 'new_000131']},
      'roles': p['roles'], 'candidate_primary': True,
      'conditions': p['conditions'], 'intervention': p['intervention'], 'model_mode': p['model_mode'],
      'criterion': p['criterion'], 'recipe': p['recipe'],
      'sources': {'r116_protocol_sha256': sha(SOURCE / 'protocol.json'),
                  'r116_input_validation_sha256': sha(SOURCE / 'input-validation.json'),
                  'r116_geometry_coverage_sha256': sha(SOURCE / 'geometry-coverage.json'),
                  'r116_runner_sha256': sha(REPO / 'scripts/probe_training_assignment_r116.py'),
                  'augmentation_audit_sha256': sha(OUT / 'augmentation-audit.json'),
                  'checkpoints': {role: p['sources']['checkpoint/' + role] for role in p['roles']}},
      'execution_prerequisites': [
          'Implement and review a dedicated runner derived from R116; freeze its source hash and complete environment/source inventory before any detector load.',
          'Regenerate the prescribed R116 native augmentation pass without loading a detector. Verify all 142 source image/label hashes, all 36 batch identities, all saved batch tensor hashes, all retained-row/visibility logs, and selected 7 batches. Stop on any mismatch; no new seed or image substitution.',
          'Save selected full batch tensors and source-to-retained mappings; freeze their file hashes and execution protocol before any forward. The expected per-array hashes are already fixed above.',
          'Retain both dropped cohort rows in accounting; do not force an invisible front into training targets or resample its transform.',
          'Check CPU memory budget and use the same pinned runtime as R116; do not begin a GPU training notebook for this diagnostic.'
      ],
      'primary_outputs': [
          'For each of 8 retained thin sources and each role/condition: native center-eligibility count, maximum IoU among all raw boxes and separately among native-eligible boxes, selected positive count and anchor IDs, assigned IoU, existing score p, pair quality, final target q; preserve unassigned cases explicitly.',
          'Count anchors changed; assigned-IoU increases, ties, decreases; gains/losses crossing IoU >= 0.50; rows without positives. Report all 8 rows and both per-role denominators, with undefined IoU for no selected positive.',
          'Show whether the chosen anchor existing score crosses the fixed 0.25 display threshold, explicitly as a diagnostic on unupdated TRAIN predictions, not a new final detection or confidence calibration result.',
          'Report source and reconstructed post-augmentation thin dimensions, all 10 source dispositions, and 2 dropped boxes separately; dropped rows are not model false negatives.'
      ],
      'secondary_outputs': [
          'All 104 other one-known, 26 zero-known and 769 two-known targets, including changed ownership/assigned-IoU/q; native formulas in zero/two-known do not imply unchanged competition.',
          'Both empty images all-anchor q/foreground ownership and losses; do not count the source-dropped fronts as negative-image cases.',
          'Per-batch target_scores_sum and native loss vector/QFL scalar, including global rescaling of unchanged groups. Keep existing beta-2 QFL and all native gains fixed.',
          'Full one2many assignment arrays and loss vector must be exactly equal across conditions because its intervention is disabled.',
          'Record resource use, every model/native-loss/native-assignment call, finite-array checks, and exact parameter/buffer/mode/RNG/cache restoration after each batch.'
      ],
      'interpretation_rules': [
          'No assignment/IoU improvement on these 8 targets provides no positive evidence for this intervention in the prescribed thin cohort; do not claim a population-wide null.',
          'An assigned-IoU gain for a target already above 0.50 is a geometric preference result, not a demonstrated recovery of a missed detection.',
          'A gain across IoU 0.50 identifies a candidate assignment mechanism for later study. Its preexisting score, all competing-target regressions and normalization effects remain part of the result; no automatic promotion.',
          'If no raw box has IoU >= 0.50, changing quality alone cannot create suitable geometry in this fixed forward. If suitable raw boxes exist but none passes the native center-eligibility gate, this intervention alone cannot assign them because that gate remains fixed; report the two situations separately.',
          'No conclusions about learned scores, gradient directions, optimized weights, final missed/extras counts, or unseen recordings are possible without a separate experiment.'
      ],
      'budget': {'model_loads': 2, 'model_forwards': 14, 'images_per_role': 28,
                 'native_E2E_calls': 28, 'native_PoseLoss26_calls': 56, 'native_assignment_calls': 56,
                 'backwards': 0, 'autograd_calls': 0, 'optimizer_updates': 0, 'EMA_updates': 0,
                 'recognition_evaluations': 0, 'parameter_sweeps': 0},
      'resource_budget': {'anticipated_loop_seconds': 90, 'maximum_loop_seconds': 300,
                  'anticipated_peak_RSS_bytes': 3 * 1024**3, 'maximum_peak_RSS_bytes': 8 * 1024**3,
                  'minimum_available_memory_bytes': 4 * 1024**3, 'threads': 2, 'interop_threads': 1,
                  'estimates_are_unmeasured_for_this_protocol': True,
                  'estimate_basis': 'The R116 four-forward loop measured 19.71s; 14 forwards may need roughly 70s but this is not a benchmark or guarantee.',
                  'stop_policy': p['resource_budget']['stop_policy']},
      'confirmed_capture_overlap': {'user_statement': 'Yes, some recordings are shared',
                  'recording_membership_available': False,
                  'consequence': 'At least some TRAIN/development recording overlap is confirmed: the current split is not recording-disjoint. Individual recording membership and the extent of overlap are unknown. This TRAIN mechanism screen makes no independent-recording generalization claim.'},
      'limits': p['limits'] + ['A single seeded augmentation realization with 8 retained thin fronts; no multiple-seed or per-recording uncertainty estimate.',
                             'The provided source checkpoint exposure must be resolved separately for any future unseen-recording claim.'],
      'promotion': False, 'execution_performed': False,
      'observed_this_preparation': {'model_loads': 0, 'model_forwards': 0, 'native_assignment_calls': 0, 'optimizer_updates': 0}
    }
    save(OUT / 'protocol.json', protocol)
    save(OUT / 'freeze.json', {'schema': 'r117-thin-design-freeze-v1',
         'protocol_sha256': sha(OUT / 'protocol.json'), 'augmentation_audit_sha256': sha(OUT / 'augmentation-audit.json'),
         'preparation_script_sha256': sha(__file__),
         'scope': 'Design and saved-trace arithmetic only. Execution runner and regenerated batch files are not yet frozen; execution remains pending.',
         'prepared_before_new_thin_batch_predictions': True,
         'new_model_loads': 0, 'new_model_forwards': 0, 'new_native_assignment_calls': 0, 'new_optimizer_updates': 0})
    print(json.dumps({'source_rows_checked': audit['reconstructed_source_rows'],
          'retained_rows_checked': audit['reconstructed_retained_rows'],
          'selected_batches': batch_indices, 'selected_targets': sum(groups),
          'known_corner_counts': groups, 'protocol_sha256': sha(OUT / 'protocol.json')}, indent=2))


if __name__ == '__main__':
    main()
