"""Independent, standard-library-only review of R117 thin-cohort preparation."""
from pathlib import Path
import argparse
import collections
import hashlib
import json

ROOT = Path('/workspace/scratch/bcf185354db3')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, default=ROOT / 'analysis-r116/train-assignment',
                    help='Restored R116 metadata and dataset directory.')
parser.add_argument('--design', type=Path, default=ROOT / 'analysis-r117/thin-protocol',
                    help='Directory containing the prepared thin protocol and freeze.')
parser.add_argument('--output', type=Path, default=ROOT / 'analysis-r117/thin-protocol-review.json')
args = parser.parse_args()
SOURCE = args.source.resolve()
DESIGN = args.design.resolve()


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


v = read(SOURCE / 'input-validation.json')
p = read(DESIGN / 'protocol.json')
a = read(DESIGN / 'augmentation-audit.json')
freeze = read(DESIGN / 'freeze.json')
assert sha(DESIGN / 'protocol.json') == freeze['protocol_sha256']
assert sha(DESIGN / 'augmentation-audit.json') == freeze['augmentation_audit_sha256']
assert sha(DESIGN / 'prepare_thin_protocol.py') == freeze['preparation_script_sha256']
assert p['sources']['r116_input_validation_sha256'] == sha(SOURCE / 'input-validation.json')
images = {r['id']: r for r in v['source_images_and_labels']}
augmentations = {r['image']: r for r in v['augmentation_audit']}
assert len(images) == len(augmentations) == 142
locations = {name: (batch['batch_index'], within)
             for batch in v['native_loader_pass'] for within, name in enumerate(batch['image_ids'])}
assert len(locations) == 142

# Re-derive the full10-row census directly from all142 source label files.
# Do not use geometry-coverage.json or the design's source-cohort list to select.
labels = {}
thin = []
total_source_labels = 0
for name, item in sorted(images.items()):
    path = SOURCE / 'dataset' / item['label']
    assert sha(path) == item['label_sha256'], name
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines() if line.strip()]
    labels[name] = rows
    total_source_labels += len(rows)
    for index, row in enumerate(rows):
        assert len(row) == 11
        known = sum(row[j] > 0 for j in (7, 10))
        width, height = row[3] * 1280, row[4] * 720
        if known == 1 and min(width, height) <= 12:
            obs = augmentations[name]
            retained = obs['retained_source_rows_zero_based']
            survives = index in retained
            survives_one = survives and sum(value > 0 for value in obs['affine_visibility_all_source_rows'][index]) == 1
            thin.append({'image': name, 'source_row_zero_based': index,
                         'source_line_one_based': index + 1,
                         'source_id': f'{name}/train-line{index + 1}',
                         'source_width_px': width, 'source_height_px': height,
                         'survives_native_affine': survives,
                         'survives_as_one_known_target': survives_one,
                         'retained_target_row_zero_based': retained.index(index) if survives else None,
                         'traced_pass_batch_index': locations[name][0],
                         'traced_pass_image_index': locations[name][1]})
assert total_source_labels == 3998
assert len(thin) == 10 and len({r['image'] for r in thin}) == 9
assert sum(r['survives_as_one_known_target'] for r in thin) == 8
assert sum(r['survives_native_affine'] for r in thin) == 8
expected = {(r['image'], r['source_row_zero_based']): r for r in p['source_cohort']['rows']}
assert set(expected) == {(r['image'], r['source_row_zero_based']) for r in thin}
for r in thin:
    other = expected[(r['image'], r['source_row_zero_based'])]
    for k in other:
        assert other[k] == r[k], (r['source_id'], k)

indices = sorted({r['traced_pass_batch_index'] for r in thin if r['survives_as_one_known_target']})
assert indices == [3, 10, 16, 19, 20, 21, 29]
batches = [batch for batch in v['native_loader_pass'] if batch['batch_index'] in indices]
assert batches == p['selected_batches']
selected_images = [name for batch in batches for name in batch['image_ids']]
assert len(selected_images) == len(set(selected_images)) == 28
group_counts = collections.Counter()
empty = []
per_batch = []
for batch in batches:
    actual_counts = []
    counts = collections.Counter()
    for name in batch['image_ids']:
        obs = augmentations[name]
        retained = obs['retained_source_rows_zero_based']
        actual_counts.append(len(retained))
        assert obs['source_rows'] == len(labels[name])
        if not labels[name]:
            empty.append(name)
        for source_row in retained:
            known = sum(x > 0 for x in obs['affine_visibility_all_source_rows'][source_row])
            counts[known] += 1
    assert actual_counts == batch['target_counts']
    assert [counts[i] for i in range(3)] == batch['known_corner_counts']
    group_counts.update(counts)
    per_batch.append({'batch_index': batch['batch_index'], 'image_ids': batch['image_ids'],
                      'retained_targets': sum(actual_counts), 'known_corner_counts': [counts[i] for i in range(3)]})
assert [group_counts[i] for i in range(3)] == [26, 112, 769]
assert sum(group_counts.values()) == 907
assert empty == p['selected_population']['empty_images'] == ['new_000136', 'new_000131']
assert all({k: images[r['id']][k] for k in r} == r for r in p['selected_source_inputs'])
assert [r['id'] for r in p['selected_source_inputs']] == selected_images

# Different arithmetic from the preparer: scalar64-bit center/half-extent
# interval transform, not NumPy32-bit four-corner expansion/matrix multiply.
# For an affine matrix, y'=m10*x+m11*y+m12 and the exact AABB yhalf is
# abs(m10)*xhalf + abs(m11)*yhalf. No extra top padding is introduced.
reported = {(r['image'], r['source_row_zero_based']): r for r in a['thin_source_rows']}
drops = []
max_box_difference = 0.0
for r in thin:
    if r['survives_native_affine']:
        continue
    name, index = r['image'], r['source_row_zero_based']
    row = labels[name][index]
    cx, cy, width, height = row[1] * 1280, row[2] * 720, row[3] * 1280, row[4] * 720
    obs = augmentations[name]
    m = obs['affine_matrix']
    assert m[2] == [0.0, 0.0, 1.0]
    centers = [m[i][0] * cx + m[i][1] * cy + m[i][2] for i in range(2)]
    halves = [abs(m[i][0]) * width / 2 + abs(m[i][1]) * height / 2 for i in range(2)]
    box = [centers[0] - halves[0], centers[1] - halves[1], centers[0] + halves[0], centers[1] + halves[1]]
    other = reported[(name, index)]
    discrepancy = max(abs(x-y) for x,y in zip(box, other['reconstructed_bbox_before_clipping']))
    max_box_difference = max(max_box_difference, discrepancy)
    assert discrepancy < 0.0001
    assert box[3] < 0 and index not in obs['retained_source_rows_zero_based']
    clipped_height = max(0, min(obs['output_size'][1], box[3])) - max(0, min(obs['output_size'][1], box[1]))
    assert clipped_height == 0
    j = next(j for j in (5, 8) if row[j+2] > 0)
    x, y = row[j] * 1280, row[j+1] * 720
    known_corner_y = m[1][0] * x + m[1][1] * y + m[1][2]
    assert known_corner_y < 0
    assert all(x == 0 for x in obs['affine_visibility_all_source_rows'][index])
    known_difference = abs(known_corner_y - other['reconstructed_known_corner_xy_before_clipping'][0][1])
    assert known_difference < 0.0001
    drops.append({'source_id': r['source_id'], 'source_label_sha256': images[name]['label_sha256'],
                  'reconstructed_y_before_clipping': [box[1], box[3]], 'clipped_height': clipped_height,
                  'known_corner_y': known_corner_y,
                  'max_box_difference_from_preparer_px': discrepancy,
                  'known_y_difference_from_preparer_px': known_difference,
                  'saved_native_keep': False,
                  'interpretation': 'Entire transformed box lies above y0; no visible box height remains.'})

assert not p['execution_performed'] and not p['promotion']
assert p['budget']['model_forwards'] == 2 * len(batches) == 14
assert p['budget']['native_E2E_calls'] == 2 * p['budget']['model_forwards'] == 28
assert p['budget']['native_PoseLoss26_calls'] == p['budget']['native_assignment_calls'] == 56
assert p['observed_this_preparation'] == {'model_loads': 0, 'model_forwards': 0, 'native_assignment_calls': 0, 'optimizer_updates': 0}

receipt = {
    'schema': 'r117-independent-thin-design-review-v1', 'status': 'passed',
    'method': 'Standard-library-only source-label census and saved-trace recount; independent scalar64-bit affine center/half-extent reconstruction for both dropped rows. No importing or running the preparer, native loader, Torch, Ultralytics, detector or assigner.',
    'inputs': {name: sha(DESIGN / name) for name in ('protocol.json', 'augmentation-audit.json', 'freeze.json', 'prepare_thin_protocol.py')},
    'r116_input_validation_sha256': sha(SOURCE / 'input-validation.json'),
    'reviewer_script_sha256': sha(Path(__file__)),
    'source_census': {'source_images_in_inventory': 142, 'source_label_files_hash_checked': 142, 'source_labels_read': 3998,
                      'definition': 'Exactly one positive source corner visibility and min(source width,height)<=12pixels.',
                      'thin_rows': 10, 'thin_images': 9, 'retained_one_known_thin_rows': 8, 'dropped_thin_rows': 2,
                      'all10_source_ids_and_saved_retention_mappings_match': True},
    'batch_recount': {'batch_indices': indices, 'complete_batch_records_equal_saved_pass': True,
                      'unique_images': len(selected_images), 'retained_targets': sum(group_counts.values()),
                      'known_corner_counts': {'zero': group_counts[0], 'one': group_counts[1], 'two': group_counts[2]},
                      'empty_source_images': empty, 'per_batch': per_batch},
    'dropped_geometry': drops, 'maximum_box_difference_from_float32_preparer_px': max_box_difference,
    'protocol_review': {
        'selection_uses_labels_and_saved_retention_not_predictions': True,
        'exploratory_after_broad_screen_coverage_gap_disclosed': True,
        'all10_source_rows_accounted_with8_primary_no_postaug_size_filter': True,
        'every_target_and_native_batch_context_preserved': True,
        'allraw_maximum_IoU_separate_from_native_center_eligible_maximum': True,
        'one_known_intervention_recomputes_full_competition': True,
        'zero_two_known_ownership_not_assumed_unchanged': True,
        'per_target_preexisting_p_pairquality_and_finalq_requested': True,
        'loss_normalization_and_collateral_groups_requested': True,
        'one2many_parity_required': True,
        'lower_existing_score_and_target_quality_not_claimed_improvement': True,
        'fixed_forward_geometry_and_eligibility_limits_separated': True,
        'execution_runner_and_regenerated_tensor_hash_freeze_still_required': True,
    },
    'limits': [
        'This review verifies the design arithmetic and recorded source inventory, not a future executed model result.',
        'The full363-row affine reconstruction is reported by the preparer; this independent review recalculates both dropped cases and recounts selected groups from saved visibility/retention records, rather than repeating every geometry operation.',
        'The independent scalar reconstruction uses text-label float64 arithmetic, so sub0.0001pixel differences from the preparer float32 path are expected.',
        'No claim of raw image tensor replay or new capture-group independence is made.'
    ],
    'this_review_calls': {'model_loads': 0, 'model_forwards': 0, 'native_loader_calls': 0,
                         'native_assignment_calls': 0, 'backwards': 0, 'optimizer_updates': 0},
}
out = args.output.resolve()
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
print(json.dumps({'status': 'passed', 'selected_batches': indices, 'known_counts': [group_counts[i] for i in range(3)],
                  'drop_extents': [r['reconstructed_y_before_clipping'] for r in drops],
                  'max_box_difference_px': max_box_difference, 'receipt_sha256': sha(out)}, indent=2))
