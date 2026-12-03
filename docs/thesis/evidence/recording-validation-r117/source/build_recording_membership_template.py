"""Read-only inventory audit; writes only its requested output directory.

The exact R113 return and R116 preparation evidence must already be restored
under --root. Original157 PNGs are read from --original-repo/data/images;
five supplementary JPEGs are read from the R116 cache and checked against the
pinned nested archive. The source Git commit is fixed, not the current branch.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path('/workspace/scratch/bcf185354db3'),
                    help='Parent directory containing restored analysis-r114 and analysis-r116 evidence.')
parser.add_argument('--repo', type=Path, default=None,
                    help='Git repository with the pinned R116 commit; default: ROOT/dl-r114.')
parser.add_argument('--output', type=Path, default=None,
                    help='Output directory; default: ROOT/analysis-r117.')
parser.add_argument('--original-repo', type=Path, default=Path('/workspace/scratch/f0caf40aa0bb/dl'),
                    help='Directory containing the157 originalPNG images under data/images/.')
args = parser.parse_args()
ROOT = args.root.resolve()
REPO = (args.repo or ROOT / 'dl-r114').resolve()
OUT = (args.output or ROOT / 'analysis-r117').resolve()
ORIGINAL_REPO = args.original_repo.resolve()
OUT.mkdir(parents=True, exist_ok=True)
COMMIT = '8c7f90e01bdc7ee757dc56f3a316b4e113f1ebda'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def blob(path: str):
    raw = subprocess.check_output(['git', 'show', f'{COMMIT}:{path}'], cwd=REPO)
    return json.loads(raw), sha(raw)


def save(name, obj):
    raw = (json.dumps(obj, indent=2, ensure_ascii=False) + '\n').encode()
    (OUT / name).write_bytes(raw)
    print(name, len(raw), sha(raw))


staging_path = ROOT / 'analysis-r114/return/extracted/staging.json'
inputs_path = ROOT / 'analysis-r116/train-assignment/input-validation.json'
staging = json.loads(staging_path.read_bytes())
inputs = json.loads(inputs_path.read_bytes())
original, original_sha = blob('data/manifest.json')
development, development_sha = blob('data/reviews/fronts-2026-12-03-r116/manifest.json')
training, training_sha = blob('data/reviews/training-fronts-2026-12-03-r113/manifest.json')
previous, previous_sha = blob('docs/thesis/evidence/report-r99/split-audit.json')
card, card_sha = blob('metadata/model_card.json')
config, config_sha = blob('metadata/training_config.json')
r43, r43_sha = blob('data/reviews/additional-fronts-2026-11-26-r43/provenance.json')
r44, r44_sha = blob('data/reviews/additional-fronts-2026-11-26-r44/provenance.json')

rows = staging['roles']['candidate']
assert len(rows) == 162
assert collections.Counter(r['split'] for r in rows) == {'train': 142, 'val': 20}
assert len({r['id'] for r in rows}) == 162
assert len({r['image_sha256'] for r in rows}) == 162
assert {(r['id'], r['split'], r['image_sha256']) for r in rows} == {
    (r['id'], r['split'], r['image_sha256']) for r in staging['roles']['reference']
}
assert {(r['id'], r['split'], r['image_sha256']) for r in rows} == {
    (r['id'], r['split'], r['image_sha256']) for r in previous['records']
}
train_rows = {r['id']: r for r in rows if r['split'] == 'train'}
input_rows = {r['id']: r for r in inputs['source_images_and_labels']}
assert set(train_rows) == set(input_rows)
assert all(train_rows[k]['image_sha256'] == input_rows[k]['image_sha256'] for k in train_rows)
assert all(train_rows[k]['label_sha256'] == input_rows[k]['label_sha256'] for k in train_rows)
dev_rows = {r['id']: r for r in rows if r['split'] == 'val'}
assert set(dev_rows) == set(development['files'])
assert all(dev_rows[k]['image_sha256'] == development['files'][k]['image_sha256'] for k in dev_rows)
for amendment in training['images']:
    row = train_rows[amendment['image_id']]
    assert row['image_sha256'] == amendment['image_sha256']
    assert row['label_sha256'] == amendment['candidate_label_sha256']
original_rows = {r['id']: r for r in original['records']}
assert len(original_rows) == 157
assert all(original_rows[r['id']]['image_sha256'] == r['image_sha256']
           for r in rows if r['source_kind'] == 'original')

template_rows = []
header_signatures = collections.Counter()
header_values = collections.defaultdict(set)
encoded_verified = 0
image_bytes = 0
exif_images = 0
for r in sorted(rows, key=lambda r: (r['split'] == 'val', r['id'])):
    if r['source_kind'] == 'original':
        local = ORIGINAL_REPO / r['image_source']
    else:
        local = ROOT / 'analysis-r116/train-assignment/cache' / r['image_source']
    raw = local.read_bytes()
    assert sha(raw) == r['image_sha256'], r['id']
    encoded_verified += 1
    image_bytes += len(raw)
    with Image.open(local) as im:
        header_signatures[(im.format, tuple(sorted(im.info)))] += 1
        exif_images += bool(im.getexif())
        for key, value in im.info.items():
            header_values[key].add(repr(value))
    template_rows.append({
        'image_id': r['id'],
        'current_split': 'train' if r['split'] == 'train' else 'development',
        'encoded_sha256': r['image_sha256'],
        'source_namespace': 'working_repository' if r['source_kind'] == 'original' else 'r44_review_archive',
        'source_path': r['image_source'],
        'recording_id': None,
        'capture_session_id': None,
        'frame_index': None,
        'identity_evidence': None,
    })

archive = ROOT / 'analysis-r116/train-assignment/cache/r44-review.zip'
archive_sha = sha(archive.read_bytes())
archive_git = subprocess.check_output(['git', 'show', f'{COMMIT}:results/review/front-mining-r44/review.zip'], cwd=REPO)
assert sha(archive_git) == archive_sha
with zipfile.ZipFile(io.BytesIO(archive_git)) as outer:
    inner_raw = outer.read('history/pr131-r43.zip')
with zipfile.ZipFile(io.BytesIO(inner_raw)) as inner:
    for r in template_rows:
        if r['source_namespace'] == 'r44_review_archive':
            assert sha(inner.read(r['source_path'])) == r['encoded_sha256'], r['image_id']
template = {
    'schema': 'recording-membership-template-r117-v1',
    'status': 'identity_inventory_verified_recording_mapping_unresolved',
    'date': '2026-12-03',
    'timezone': 'Asia/Hong_Kong',
    'source_repository': 'Siuuuers/dl',
    'source_commit': COMMIT,
    'user_confirmation': {
        'source': 'Direct user reply in the ongoing project conversation on 2026-12-03.',
        'question': 'Do you know whether the 142 TRAIN photographs and the 20 development photographs include frames from the same video recordings?',
        'answer': 'Yes, some recordings are shared',
        'established': 'At least some source recordings occur in both current TRAIN and development splits.',
        'not_established': [
            'Which photographs share a recording or capture session.',
            'The number of recordings or proportion of overlapping photographs.',
            'Temporal separation or physical-scene independence.',
            'Exact or near-duplicate image identity.',
        ],
    },
    'counts': {'train': 142, 'development': 20, 'total': 162, 'recording_ids_known': 0},
    'field_contract': {
        'current_split': 'Historical dataset role only; repository val means development. This template does not propose or apply a new split.',
        'source_path': 'Path relative to the source_namespace definition below. File hashes identify exact encoded originals.',
        'recording_id': 'One stable ID for one physical recording; same ID on every image extracted from it. Null means unknown, not a unique group.',
        'capture_session_id': 'Shared acquisition-session ID when several video files belong to one session. Null means unknown.',
        'frame_index': 'Original frame number within the identified recording, only with source evidence; filename suffix alone is insufficient.',
        'identity_evidence': 'Citation to the source video/extraction log, or a documented user-confirmed mapping. Leave null until supplied.',
        'namespace_warning': 'new_, old_, and frame_ are filename/source namespaces, not verified recording IDs or capture-session groups.',
        'grouping_warning': 'Do not assign every null row a different group and do not infer recording groups from visual similarity alone.',
    },
    'source_namespaces': {
        'working_repository': {'repository': 'Siuuuers/dl', 'commit': COMMIT},
        'r44_review_archive': {
            'repository': 'Siuuuers/dl', 'commit': COMMIT,
            'archive_path': 'results/review/front-mining-r44/review.zip',
            'archive_sha256': archive_sha,
            'nested_archive_member': 'history/pr131-r43.zip',
            'nested_archive_sha256': sha(inner_raw),
            'path_meaning': 'Member path inside the named nested archive, which is itself a member of the frozen outer archive.',
        },
    },
    'annotation_references': {
        'train_amendment_manifest': {
            'path': 'data/reviews/training-fronts-2026-12-03-r113/manifest.json',
            'sha256': training_sha,
            'note': 'Two-file amendment release; full actual142-photo candidate inventory is the pinned R113 return staging.json.',
        },
        'development_manifest': {
            'path': 'data/reviews/fronts-2026-12-03-r116/manifest.json',
            'sha256': development_sha,
            'note': 'Current20-photo development reference; changes labels only, not source images.',
        },
        'r113_return_inventory': {
            'source_pr': 'https://github.com/Siuuuers/dl/pull/191',
            'source_commit': 'b8afadf45667d936866471ad812a8bdc502f7b69',
            'path_in_return': 'staging.json',
            'sha256': sha(staging_path.read_bytes()),
            'role': 'candidate',
        },
    },
    'verification': {
        'unique_image_ids': 162,
        'unique_encoded_sha256': 162,
        'source_encoded_files_hash_checked': encoded_verified,
        'candidate_and_reference_image_identity_sets_equal': True,
        'actual142_train_input_image_and_label_hashes_equal': True,
        'r116_development_image_hashes_equal': True,
        'r113_changed_training_label_hashes_equal': True,
        'all5_supplementary_images_verified_inside_pinned_nested_archive': True,
        'membership_and_encoded_hashes_equal_r99_split_audit': True,
        'recording_groups_inferred': 0,
        'split_mutations': 0,
        'model_forwards': 0,
    },
    'records': template_rows,
}
save('recording-membership-template-r117.json', template)

audit = {
    'schema': 'recording-lineage-audit-r117-v1',
    'source_commit': COMMIT,
    'scope': 'Read-only inspection of the actual142 TRAIN plus20development identity inventories, relevant original/model/additional-image provenance, and all162 local original image headers. No complete upstream-history search or source-video reconstruction.',
    'result': 'No exact image-to-recording or capture-session mapping found in the inspected sources. Some cross-split recording overlap is separately confirmed by the user.',
    'inventories': {
        'original_manifest': {'path': 'data/manifest.json', 'sha256': original_sha,
            'record_count': 157, 'record_fields': sorted(set().union(*(set(r) for r in original['records']))),
            'source_bucket_counts': [{'bucket': bucket, 'split': split, 'images': n} for (bucket, split), n in sorted(collections.Counter((r['source_group'], r['split']) for r in original['records']).items())]},
        'actual_r113_training_return': {'path_in_return': 'staging.json', 'sha256': sha(staging_path.read_bytes()),
            'records_per_role': {k: len(v) for k, v in staging['roles'].items()},
            'record_fields': sorted(set().union(*(set(r) for r in rows)))},
        'r116_actual_train_inputs': {'path_in_r116_evidence_capsule': 'input-validation.json', 'sha256': sha(inputs_path.read_bytes()),
            'record_count': len(inputs['source_images_and_labels']),
            'record_fields': sorted(set().union(*(set(r) for r in inputs['source_images_and_labels'])))},
    },
    'image_header_inspection': {
        'images': 162, 'encoded_files_hash_checked': encoded_verified, 'encoded_bytes': image_bytes,
        'exif_images': exif_images,
        'metadata_signatures': [{'format': fmt, 'keys': list(keys), 'count': count} for (fmt, keys), count in sorted(header_signatures.items())],
        'metadata_values': {k: sorted(v) for k, v in sorted(header_values.items())},
        'limit': 'Pillow-exposed header fields inspected; this is not a claim that a mapping cannot exist in external acquisition logs or the original videos.',
    },
    'prior_exact_identity_audit': {
        'path': 'docs/thesis/evidence/report-r99/split-audit.json', 'sha256': previous_sha,
        'recorded_cross_split_overlap': previous['cross_split_overlap'],
        'current_membership_and_encoded_image_hashes_equal_previous': True,
        'fresh_decoded_rgb_recomputation': False,
        'limit': 'Exact-photo nonidentity and shared-recording origin are compatible; the former never proves session independence.',
    },
    'initializer_history': {
        'model_card_path': 'metadata/model_card.json', 'model_card_sha256': card_sha,
        'training_config_path': 'metadata/training_config.json', 'training_config_sha256': config_sha,
        'cassette_epoch173_checkpoint_sha256': card['sha256'],
        'original_initializer_sha256': card['original_initialization_sha256'],
        'documented_original_initializer': config['initialization'],
        'original_train_images': card['training_images'], 'original_development_images': card['validation_images'],
        'checkpoint_selection': card['selection'],
        'r113_pair_initializers': staging['initializers'],
        'implication': 'Reusing cassette epoch173 retains its original137 training exposure and20-development checkpoint selection. A later group-held-out fine-tune cannot erase that history. A genuinely recording-disjoint trained evaluation must audit the complete initialization chain and start before any cassette exposure to its held-out groups.',
        'limit': 'Original COCO initialization is documented by source metadata and hash here; its training data are not newly audited or downloaded.',
    },
    'historical_provenance': {
        'r43_path': 'data/reviews/additional-fronts-2026-11-26-r43/provenance.json', 'r43_sha256': r43_sha,
        'r44_path': 'data/reviews/additional-fronts-2026-11-26-r44/provenance.json', 'r44_sha256': r44_sha,
        'extra_pool_session_limit': r44['additional_pool']['session_limit'],
        'extra_namespace_note': r43['frame_explanation']['rename_mapping'],
        'extra_export_time_note': r43['frame_explanation']['pool'],
        'video_origin_note': 'data/candidates/video-continuity-proposal-2026-11-14/README.md records earlier user identification of new_ images as video frames and explicitly says filename proximity does not prove sampling timestamps.',
    },
    'missing_information': ['Exact image-to-recording mapping for162images.', 'Session relationships between recordings.', 'Original frame indices/times and extraction identity evidence, if available.'],
    'not_inferred': ['Number of independent recordings or sessions.', 'Overlap proportion.', 'Any individual same-recording pair.', 'Near-duplicate status.', 'Magnitude of optimistic generalization bias.'],
    'repository_mutations': 0,
    'model_forwards': 0,
}
save('recording-lineage-audit-r117.json', audit)
