#!/usr/bin/env python3
"""R78: fixed-checkpoint, whole-image encoded-intensity sensitivity; no training."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import importlib.metadata as md
import importlib.util
import io
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import urllib.request
from zipfile import ZipFile

sys.dont_write_bytecode = True
from evaluate_pose import INFERENCE, _prediction_records, parse_pose_labels
from pose_checkpoint import check_loaded_pose_model
from run_training_label_comparison_r61 import (ASSET_COMMIT, checked, digest, encoded,
    frozen, need, read, score_native, sha, write_zip)
from run_inference_ablation_r53 import (COUNT_KEYS, INDEX_KEYS, INFERENCE_SOURCE_HASHES,
    PINNED_PACKAGES, TOLERANCES, endpoint_state, numeric_drift)

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'baomai-intensity-probe-r78'
PROTOCOL_PATH = 'docs/thesis/evidence/intensity-probe-r78/protocol.json'
R73 = 'data/reviews/fronts-2026-11-29-r73'
R73_SHA = '34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c'
LABEL_ARCHIVE_SHA = '33dbf73b0d8e145fb0aa74184b16a306d148f0b177787349b13465e7b77c3974'
ARMS = ('native_decay', 'constant_many')
GAINS = ('0.8', '1.0', '1.2')
RETURNS = {
    'r76': {
        'seed': 46, 'pr': 159, 'commit': '31cad55b89772ac4ca4ad46e63b0c1655b6ce022',
        'path': 'results/t4/baomai-branch-schedule-r76-t4-001',
        'manifest_sha256': '0a199df40432f615565823f15a2076363b210690b2808ade74997781ada9900c',
        'evidence_sha256': 'fa9a376ff42a457b1c3d7147f2c1a90dbce9e9e3585234c53bd95aed3cf1581d',
        'members': {
            'plan.json': 'fbd84b7e461644afbf31198ee1e6ad964984f81afa4c2b6496232c14cad0aabc',
            'summary.json': '2fe679e95513686cf87edd0ed0388c2f9f7a4e5bba379181d17cc2ee9c26dbfa',
            'native-predictions.json.gz': 'e66e21e65403334e57fefa6d0523d60cb6b3463f4c1db3384583d53c9aa0c02a'},
        'models': {
            'native_decay': '5dffc0b58d186c528fd353c3c29abbe89be04ab5372afe5f7fbfd2f459ce8ad7',
            'constant_many': '72b092c07b5b51e254d75b2b5d0eb53167dacf23cf99e031b5eb880d887c0478'}},
    'r77': {
        'seed': 47, 'pr': 160, 'commit': 'f81fa28d41b189cb961467558190c193ca5cf72c',
        'path': 'results/t4/baomai-branch-schedule-r77-t4-001',
        'manifest_sha256': '7696e4a51efe6cf13edc20ff8f599293e4784ac53292d34f80d2f91812250fed',
        'evidence_sha256': '40b48566cb148213c651718b3545e1323f23e98cd4c099b222f856add801c7b9',
        'members': {
            'plan.json': '3e3c5f061e711c2d5096b7728061128c16c32c8a6d388019d92c7626de15af7d',
            'summary.json': '03b46b14d841f9714ef8e3277166f4f0e5fd40f530b8cc3b6c8388a30242a59f',
            'native-predictions.json.gz': 'cb2e32fd90026d57c27d96b18366f46a15c1262691fc3c14cad4ff18966f0b66'},
        'models': {
            'native_decay': 'f489b50c8754efa689c43ff3516d542df811d5684c2b701ede622cd131e9f976',
            'constant_many': '995f7571bdce91056bb7c93a6148bf82c7f3fc82f802b1c6b89c768b19516d25'}}}


def protocol():
    return {'schema': 'intensity-probe-r78-protocol-v1', 'returns': RETURNS,
        'question': 'How do four fixed checkpoints respond to the same global encoded-intensity changes?',
        'gains': list(GAINS), 'identity_gain': '1.0',
        'transform': 'uint8 BGR; identity is an exact copy; otherwise clip(rint(float64(image)*gain),0,255).astype(uint8); NumPy round-to-nearest-even',
        'clipping': 'Fractions count pre-round channel values strictly outside [0,255]; pixel fraction counts any affected channel. Existing saturation is reported separately.',
        'image_geometry': [1280, 720], 'views': ['original', 'reflected'],
        'inference': {**INFERENCE, 'conf': .25, 'precision': 'float32', 'ordinary_one2many': True},
        'scoring': 'Frozen run_training_label_comparison_r61.score_native; score>0.25, matching>=0.50, endpoint>=0.50, native/postclip NMS0.70, unchanged mutual box association and half-weight corner averaging.',
        'references': {'primary': 'r73', 'counts': {'r73': 658, 'supplied664': 664, 'frozen666': 666, 'r50': 654}, 'r73_manifest_sha256': R73_SHA},
        'identity_tolerances': TOLERANCES,
        'identity_gate': 'All four checkpoints and both raw views must pass numeric tolerances and exactly preserve filtering, associations, match/miss/extra/duplicate IDs and endpoint threshold states on all four references before any nonidentity inference.',
        'inference_calls': {'identity': 160, 'nonidentity': 320, 'total_if_gate_passes': 480},
        'packages': PINNED_PACKAGES, 'inference_source_sha256': INFERENCE_SOURCE_HASHES,
        'training': False, 'automatic_promotion': False, 'development_only': True,
        'interpretation': 'Sensitivity of existing models to digital pixel values, not a measurement of physical illumination or proof of the cause of natural misses. No gain, checkpoint, threshold or deployment policy is selected by this probe.'}


def source_files(root):
    pending = {Path(__file__).name, 'build_intensity_probe_r78_notebook.py', 'validate_intensity_probe_r78.py'}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / 'scripts' / name
        need(path.is_file(), 'Missing source: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            pending.update(m.split('.')[0] + '.py' for m in modules if (root / 'scripts' / (m.split('.')[0] + '.py')).is_file())
    return {**{'scripts/' + n: sha(root / 'scripts' / n) for n in sorted(seen)}, PROTOCOL_PATH: sha(root / PROTOCOL_PATH)}


def source_identity(root, commit, driver_sha):
    need(root == ROOT and re.fullmatch('[0-9a-f]{40}', commit or '') and re.fullmatch('[0-9a-f]{64}', driver_sha or ''), 'Full published source identities required')
    need(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == commit, 'Wrong source commit')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip(), 'Changed source preserved; use a fresh pinned checkout')
    checked(Path(__file__), driver_sha)
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published protocol differs')
    return {'commit': commit, 'driver_sha256': driver_sha, 'files_sha256': source_files(root)}


def transform(image, gain):
    import numpy as np
    need(isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3 and min(image.shape[:2]) > 0, 'Expected nonempty uint8 BGR array')
    need(gain in GAINS, 'Unknown fixed gain')
    values = image.astype(np.float64) * float(gain)
    lower, upper = values < 0., values > 255.
    output = np.ascontiguousarray(image.copy() if gain == '1.0' else np.clip(np.rint(values), 0, 255).astype(np.uint8))
    return output, {'gain': gain, 'channel_values': int(image.size), 'pixels': int(image.shape[0] * image.shape[1]),
        'clipped_low_channel_fraction': float(lower.mean()), 'clipped_high_channel_fraction': float(upper.mean()),
        'clipped_any_pixel_fraction': float(np.any(lower | upper, axis=2).mean()),
        'original_zero_channel_fraction': float((image == 0).mean()), 'original_255_channel_fraction': float((image == 255).mean()),
        'output_zero_channel_fraction': float((output == 0).mean()), 'output_255_channel_fraction': float((output == 255).mean()),
        'decoded_bgr_sha256': digest(image.tobytes()), 'transformed_bgr_sha256': digest(output.tobytes())}


def obtain(url, path, identity):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        need(digest(data) == identity, 'Downloaded bytes differ: ' + path.name)
        frozen(path, data)
    return checked(path, identity)


def validate_manifest(name, manifest):
    descriptor = RETURNS[name]
    need(manifest['status'] == 'completed' and manifest['evidence_file'] == f'baomai-branch-schedule-{name}-results.zip' and manifest['evidence_sha256'] == descriptor['evidence_sha256'], 'Return evidence metadata differs')
    need(set(manifest['models']) == set(ARMS), 'Return checkpoint membership differs')
    for arm, model in manifest['models'].items():
        need(model['model_sha256'] == descriptor['models'][arm] and model['model_file'] == arm + '-last.pt' and model['model_bytes'] > 0, 'Checkpoint identity differs')
        need(model['parts'] and sum(p['member_bytes'] for p in model['parts']) == model['model_bytes'], 'Checkpoint part sizes differ')
        for i, part in enumerate(model['parts']):
            member = model['model_file'] + '.part' + str(i).zfill(2)
            need(part['member'] == member and part['file'] == member + '.zip' and part['bytes'] > 0 and re.fullmatch('[0-9a-f]{64}', part['sha256']) and re.fullmatch('[0-9a-f]{64}', part['member_sha256']), 'Checkpoint part metadata differs')


def reference_descriptors(plan, manifest):
    result = {name: {i: dict(row) for i, row in ref['labels'].items()} for name, ref in plan['references'].items()}
    result['r73'] = {i: {'path': R73 + '/' + row['path'], 'sha256': row['sha256']} for i, row in manifest['files'].items()}
    return result


def load_inputs(payload):
    """Verify compact original input bytes; no image/model import or network access."""
    plans, summaries, native = {}, {}, {}
    for name, descriptor in RETURNS.items():
        need(digest(payload[name + '/return-manifest.json']) == descriptor['manifest_sha256'], 'Return manifest differs')
        validate_manifest(name, json.loads(payload[name + '/return-manifest.json']))
        for member, identity in descriptor['members'].items():
            need(digest(payload[f'{name}/{member}']) == identity, 'Archived input differs: ' + name + '/' + member)
        plans[name] = json.loads(payload[name + '/plan.json'])
        summaries[name] = json.loads(payload[name + '/summary.json'])
        native[name] = json.loads(gzip.decompress(payload[name + '/native-predictions.json.gz']))
        need(summaries[name]['model_sha256'] == descriptor['models'] and set(native[name]) == set(ARMS), 'Archived checkpoint roles differ')
    rows = [[r for r in plans[n]['roles'][ARMS[0]] if r['split'] == 'val'] for n in RETURNS]
    need(rows[0] == rows[1] and len(rows[0]) == 20 and len({r['id'] for r in rows[0]}) == 20, 'Development image membership differs')
    need(plans['r76']['references'] == plans['r77']['references'], 'Historical references differ')
    need(digest(payload['r73-manifest.json']) == R73_SHA, 'R73 manifest differs')
    descriptors = reference_descriptors(plans['r76'], json.loads(payload['r73-manifest.json']))
    refs = {}
    for reference, labels in descriptors.items():
        refs[reference] = {}
        for identity, row in labels.items():
            data = payload['reference-files/' + row['path']]
            need(digest(data) == row['sha256'], 'Reference label differs: ' + row['path'])
            refs[reference][identity] = parse_pose_labels(data.decode(), 1280, 720, identity)
        need(set(refs[reference]) == {r['id'] for r in rows[0]} and sum(map(len, refs[reference].values())) == protocol()['references']['counts'][reference], 'Reference count or membership differs')
    for name in RETURNS:
        measurement, _ = score_native(refs, native[name], baseline=ARMS[0])
        for key in ('references', 'paired_changes'):
            need(measurement[key] == summaries[name]['measurement'][key], 'Archived score replay differs: ' + name + '/' + key)
    return {'references': refs, 'images': rows[0], 'expected': {name + '_' + arm: native[name][arm] for name in RETURNS for arm in ARMS}, 'summaries': summaries}


def prepared_inputs(work):
    directory = work / 'inputs'
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


def prepare(work, cache, source):
    payload, manifests = {}, {}
    for name, descriptor in RETURNS.items():
        base = f"https://raw.githubusercontent.com/Siuuuers/dl/{descriptor['commit']}/{descriptor['path']}/"
        folder = cache / name
        manifest_path = obtain(base + 'return-manifest.json', folder / 'return-manifest.json', descriptor['manifest_sha256'])
        manifest = manifests[name] = read(manifest_path)
        validate_manifest(name, manifest)
        payload[name + '/return-manifest.json'] = manifest_path.read_bytes()
        archive_path = obtain(base + manifest['evidence_file'], folder / manifest['evidence_file'], descriptor['evidence_sha256'])
        with ZipFile(archive_path) as archive:
            inventory = json.loads(archive.read('inventory.json'))
            need(archive.testzip() is None and len(archive.namelist()) == len(set(archive.namelist())) and set(archive.namelist()) == set(inventory) | {'inventory.json'}, 'Return archive membership/CRC differs')
            for member, info in inventory.items():
                data = archive.read(member)
                need(info == {'bytes': len(data), 'sha256': digest(data)}, 'Return member differs')
            payload.update({name + '/' + m: archive.read(m) for m in descriptor['members']})
            if name == 'r76':
                payload['r73-manifest.json'] = archive.read('source/' + R73 + '/manifest.json')
                plan = json.loads(payload[name + '/plan.json'])
                labels_zip = archive.read('inputs/training-labels-pr158.zip')
                need(digest(labels_zip) == LABEL_ARCHIVE_SHA, 'Archived reference-label container differs')
                with ZipFile(io.BytesIO(labels_zip)) as labels:
                    for reference, values in reference_descriptors(plan, json.loads(payload['r73-manifest.json'])).items():
                        for row in values.values():
                            payload['reference-files/' + row['path']] = (archive if reference == 'r73' else labels).read('source/' + row['path'])
        for arm, model in manifest['models'].items():
            chunks = []
            for part in model['parts']:
                wrapper = obtain(base + part['file'], folder / part['file'], part['sha256'])
                need(wrapper.stat().st_size == part['bytes'], 'Checkpoint wrapper length differs')
                with ZipFile(wrapper) as archive:
                    need(archive.namelist() == [part['member']] and archive.testzip() is None, 'Checkpoint wrapper members differ')
                    data = archive.read(part['member'])
                need(len(data) == part['member_bytes'] and digest(data) == part['member_sha256'], 'Checkpoint chunk differs')
                chunks.append(data)
            model_bytes = b''.join(chunks)
            need(len(model_bytes) == model['model_bytes'] and digest(model_bytes) == model['model_sha256'], 'Reconstructed checkpoint differs')
            frozen(work / 'models' / (name + '_' + arm + '.pt'), model_bytes)
    inputs = load_inputs(payload)
    for relative, data in payload.items():
        frozen(work / 'inputs' / relative, data)
    def image_asset(row):
        original = obtain(f"https://media.githubusercontent.com/media/Siuuuers/dl/{ASSET_COMMIT}/{row['image_source']}", cache / row['image_source'], row['image_sha256'])
        frozen(work / 'images' / (row['id'] + '.png'), original.read_bytes())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(image_asset, inputs['images']))
    frozen(work / 'source.json', encoded(source))
    frozen(work / 'preflight.json', encoded({'status': 'passed', 'models': 4, 'photographs': 20, 'reference_counts': protocol()['references']['counts'], 'archived_scores_replayed': True, 'fresh_inference': False, 'training': False}))
    print('Verified four returned checkpoints, 20 images, four references and archived score replay.', flush=True)


def baseline_gate(refs, expected, actual):
    failures, maximum = [], {k: 0. for k in TOLERANCES}
    for view in ('original', 'reflected'):
        need(set(actual[view]) == set(expected[view]), 'Control image membership differs')
        for image in expected[view]:
            delta, failed = numeric_drift(expected[view][image], actual[view][image])
            failures.extend(view + '/' + image + '/' + f for f in failed)
            for key, value in delta.items():
                maximum[key] = max(maximum[key], value)
    _, details = score_native(refs, {'archived': expected, 'fresh': actual}, baseline='archived')
    for image in expected['original']:
        for view in ('original', 'reflected'):
            a, b = (details['suppression'][arm][image][view] for arm in ('archived', 'fresh'))
            for key in ('primary_prediction_count', 'retained_primary_prediction_ids'):
                if a[key] != b[key]: failures.append(image + '/' + view + '/' + key)
            for key in ('primary_prediction_id', 'suppressor_primary_prediction_id'):
                if [r[key] for r in a['suppressed_predictions']] != [r[key] for r in b['suppressed_predictions']]: failures.append(image + '/' + view + '/suppressed_ids')
        a, b = (details['associations'][arm][image] for arm in ('archived', 'fresh'))
        if [{k: v for k, v in r.items() if k != 'box_iou'} for r in a] != [{k: v for k, v in r.items() if k != 'box_iou'} for r in b]: failures.append(image + '/association')
    for reference, gold in refs.items():
        for output in ('original', 'two_view'):
            for image, targets in gold.items():
                a, b = (details['per-image'][reference][arm][output][image] for arm in ('archived', 'fresh'))
                if any(a[k] != b[k] for k in (*COUNT_KEYS, *INDEX_KEYS)) or [(m['gold_index'], m['prediction_index']) for m in a['matches']] != [(m['gold_index'], m['prediction_index']) for m in b['matches']]: failures.append(reference + '/' + output + '/' + image + '/discrete_outcomes')
                if len(a['endpoint_errors_px']) == len(b['endpoint_errors_px']):
                    for x, y in zip(a['endpoint_errors_px'], b['endpoint_errors_px']): maximum['endpoint_error_px'] = max(maximum['endpoint_error_px'], abs(x-y))
                maps = [{m['gold_index']: m['prediction_index'] for m in score['matches']} for score in (a, b)]
                for i, target in enumerate(targets):
                    states = [endpoint_state(target, details['predictions'][arm][output][image][mapping[i]] if i in mapping else None) for arm, mapping in zip(('archived', 'fresh'), maps)]
                    if any(states[0][key] != states[1][key] for key in ('returned_visible_slots', 'within5', 'within10')): failures.append(f'{reference}/{output}/{image}/R{i+1:03d}/endpoint_state')
                    for tolerance in (5, 10):
                        flags = [[error is not None and error <= tolerance for error in state['errors_px']] for state in states]
                        if flags[0] != flags[1]: failures.append(f'{reference}/{output}/{image}/R{i+1:03d}/individual_endpoint_within{tolerance}')
    failures.extend(key for key, value in maximum.items() if value > TOLERANCES[key])
    return {'passed': not failures, 'exact_json_equal': expected == actual, 'maximum_drift': maximum, 'tolerances': TOLERANCES, 'failures': sorted(set(failures))}


def measure(refs, native):
    result, details = score_native(refs, native, baseline='1.0')
    result['protocol'] = protocol()['scoring']
    result['primary_reference'] = 'r73'
    result['detection_changes'] = {}
    for reference, arms in details['cases'].items():
        result['detection_changes'][reference] = {}
        for gain, outputs in arms.items():
            result['detection_changes'][reference][gain] = {}
            for output, cases in outputs.items():
                summary = result['references'][reference][gain][output]
                errors = [r['maximum_corner_error_px'] for r in cases if r['maximum_corner_error_px'] is not None]
                need(all(r['complete_reference'] for r in cases if r['maximum_corner_error_px'] is not None)
                     and len(errors) == summary['pairs']['returned_pairs'], 'Continuous pair-error denominator differs')
                summary['mean_maximum_corner_error_px'] = statistics.mean(errors) if errors else None
                summary['mean_maximum_corner_error_denominator'] = len(errors)
                summary['known_corner_groups'] = {str(k): {'fronts': sum(sum(p[2] > 0 for p in refs[reference][r['image']][r['reference_index']]['keypoints']) == k for r in cases), 'missed': sum(not r['detected'] and sum(p[2] > 0 for p in refs[reference][r['image']][r['reference_index']]['keypoints']) == k for r in cases)} for k in (0, 1, 2)}
                changes = {'gained': [], 'lost': []}
                for a, b in zip(arms['1.0'][output], cases):
                    need((a['image'], a['reference_index']) == (b['image'], b['reference_index']), 'Case identities differ')
                    identity = a['image'] + '/R' + str(a['reference_index'] + 1).zfill(3)
                    if not a['detected'] and b['detected']: changes['gained'].append(identity)
                    if a['detected'] and not b['detected']: changes['lost'].append(identity)
                result['detection_changes'][reference][gain][output] = changes
    return result, details


def analyze(inputs, native):
    gates = {key: baseline_gate(inputs['references'], expected, native[key]['1.0']) for key, expected in inputs['expected'].items()}
    passed = all(g['passed'] for g in gates.values())
    need(set(native) == set(inputs['expected']) and all(set(arms) == (set(GAINS) if passed else {'1.0'}) for arms in native.values()), 'Gain membership or failed-control handling differs')
    measurements, details = {}, {}
    if passed:
        for key, arms in native.items(): measurements[key], details[key] = measure(inputs['references'], arms)
    return gates, measurements, details


def run(work, source, device):
    if (work / (PREFIX + '-results.zip')).exists(): return verify(work, source)
    for package, version in PINNED_PACKAGES.items(): need(md.version(package) == version, 'Package version differs: ' + package)
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from partial_classification_r51 import verify_native_sources
    verify_native_sources()
    package_root = Path(importlib.util.find_spec('ultralytics').origin).parent
    for relative, identity in INFERENCE_SOURCE_HASHES.items(): checked(package_root / relative, identity)
    need(device == 'cpu' or torch.cuda.is_available(), 'Requested GPU unavailable')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    payload = prepared_inputs(work)
    inputs = load_inputs(payload)
    images, transformed, photometry = {}, {}, {}
    for row in inputs['images']:
        image = cv2.imread(str(checked(work / 'images' / (row['id'] + '.png'), row['image_sha256'])), cv2.IMREAD_COLOR)
        need(image is not None and image.shape == (720, 1280, 3) and image.dtype == np.uint8, 'Decoded image differs')
        images[row['id']] = image
        for gain in GAINS:
            transformed.setdefault(gain, {})[row['id']], photometry.setdefault(gain, {})[row['id']] = transform(image, gain)
    runtime = {'python': platform.python_version(), 'platform': platform.platform(), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'device': device, 'gpu': torch.cuda.get_device_name(0) if device != 'cpu' else None, 'packages': {n: md.version(n) for n in (*PINNED_PACKAGES, 'torchvision')}, 'torch_threads': torch.get_num_threads(), 'tf32': False, 'cudnn_benchmark': False, 'cudnn_deterministic': True, 'inference': protocol()['inference'], 'inference_sources_verified': INFERENCE_SOURCE_HASHES}
    native, calls, models = {}, [], {}
    def infer(key, gains):
        name, arm = key.split('_', 1)
        model = YOLO(str(checked(work / 'models' / (key + '.pt'), RETURNS[name]['models'][arm])))
        check_loaded_pose_model(model)
        head = model.model.model[-1]
        need(type(head).__name__ == 'Pose26' and head.nc == 1 and head.reg_max == 1, 'Native model architecture differs')
        models[key] = RETURNS[name]['models'][arm]
        for gain in gains:
            native.setdefault(key, {})[gain] = {'original': {}, 'reflected': {}}
            for identity in sorted(images):
                array = transformed[gain][identity]
                for view, raster in (('original', array), ('reflected', np.ascontiguousarray(array[:, ::-1]))):
                    prediction = model.predict(source=raster, device=device, conf=.25, **INFERENCE)[0]
                    need(not model.predictor.model.end2end and not model.predictor.model.fp16 and tuple(prediction.orig_shape) == (720, 1280), 'Ordinary one2many FP32/original geometry differs')
                    native[key][gain][view][identity] = _prediction_records(prediction)
                    calls.append([key, gain, view, identity])
            print(key, 'gain', gain, 'complete', flush=True)
        del model
        if device != 'cpu': torch.cuda.empty_cache()
    for key in inputs['expected']: infer(key, ('1.0',))
    gates = {key: baseline_gate(inputs['references'], expected, native[key]['1.0']) for key, expected in inputs['expected'].items()}
    if all(g['passed'] for g in gates.values()):
        print('All four identity controls passed; running the two fixed gains.', flush=True)
        for key in inputs['expected']: infer(key, ('0.8', '1.2'))
    else: print('Identity control failed; nonidentity inference was not run.', flush=True)
    for identity, image in images.items(): need(digest(image.tobytes()) == photometry['1.0'][identity]['decoded_bgr_sha256'], 'Original pixels mutated')
    for gain, values in transformed.items():
        for identity, image in values.items(): need(digest(image.tobytes()) == photometry[gain][identity]['transformed_bgr_sha256'], 'Transformed pixels mutated during inference')
    gates, measurements, details = analyze(inputs, native)
    valid = all(g['passed'] for g in gates.values())
    summary = {'schema': 'intensity-probe-r78-result-v1', 'status': 'completed' if valid else 'blocked_identity', 'interpretation_allowed': valid, 'training': False, 'fresh_inference': True, 'automatic_promotion': False, 'development_only': True, 'model_sha256': models, 'inference_calls': len(calls), 'measurement': measurements, 'interpretation': protocol()['interpretation']}
    files = {'summary.json': encoded(summary), 'protocol.json': encoded(protocol()), 'source.json': encoded(source), 'runtime.json': encoded(runtime), 'photometry.json': encoded(photometry), 'calls.json': encoded(calls), 'baseline-gates.json': encoded(gates), 'native-predictions.json.gz': gzip.compress(encoded(native), mtime=0), 'replay-details.json.gz': gzip.compress(encoded(details), mtime=0), **{'inputs/' + k: v for k, v in payload.items()}}
    for relative, identity in source['files_sha256'].items(): files['source/' + relative] = checked(ROOT / relative, identity).read_bytes()
    files['inventory.json'] = encoded({k: {'bytes': len(v), 'sha256': digest(v)} for k, v in files.items()})
    write_zip(work / (PREFIX + '-results.zip'), files)
    frozen(work / 'summary.json', encoded(summary))
    return verify(work, source)


def verify(work, source):
    target = work / (PREFIX + '-results.zip')
    with ZipFile(target) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        inventory = json.loads(files['inventory.json'])
        need(archive.testzip() is None and len(archive.namelist()) == len(files) and set(files) == set(inventory) | {'inventory.json'}, 'Result ZIP membership/CRC differs')
    need(inventory == {k: {'bytes': len(v), 'sha256': digest(v)} for k, v in files.items() if k != 'inventory.json'}, 'Result inventory differs')
    need(json.loads(files['source.json']) == source and json.loads(files['protocol.json']) == protocol(), 'Returned source/protocol differs')
    for relative, identity in source['files_sha256'].items(): need(digest(files['source/' + relative]) == identity, 'Returned source file differs')
    inputs = load_inputs({k.removeprefix('inputs/'): v for k, v in files.items() if k.startswith('inputs/')})
    native = json.loads(gzip.decompress(files['native-predictions.json.gz']))
    gates, measurements, details = analyze(inputs, native)
    need(json.loads(files['baseline-gates.json']) == gates and json.loads(gzip.decompress(files['replay-details.json.gz'])) == details, 'Gate/details replay differs')
    summary = json.loads(files['summary.json'])
    passed = all(g['passed'] for g in gates.values())
    expected_calls = {(key, gain, view, i) for key, arms in native.items() for gain, views in arms.items() for view, images in views.items() for i in images}
    calls = [tuple(row) for row in json.loads(files['calls.json'])]
    need(len(calls) == len(set(calls)) and set(calls) == expected_calls and len(calls) == (480 if passed else 160), 'Inference call membership differs')
    need(all(row[1] == '1.0' for row in calls[:160]) and all(row[1] != '1.0' for row in calls[160:]), 'Identity controls did not precede treatment')
    need(summary['measurement'] == measurements and summary['interpretation_allowed'] == passed and summary['status'] == ('completed' if passed else 'blocked_identity') and summary['inference_calls'] == len(calls), 'Summary replay differs')
    need(summary['model_sha256'] == {name + '_' + arm: d['models'][arm] for name, d in RETURNS.items() for arm in ARMS} and summary['training'] is False and summary['automatic_promotion'] is False and summary['fresh_inference'] is True, 'Result model/experiment declaration differs')
    photometry = json.loads(files['photometry.json'])
    need(set(photometry) == set(GAINS) and all(set(rows) == {r['id'] for r in inputs['images']} for rows in photometry.values()), 'Photometry membership differs')
    for identity, row in photometry['1.0'].items(): need(row['decoded_bgr_sha256'] == row['transformed_bgr_sha256'] and row['clipped_any_pixel_fraction'] == 0., 'Identity pixel evidence differs')
    runtime = json.loads(files['runtime.json'])
    need(all(runtime['packages'][name] == version for name, version in PINNED_PACKAGES.items()) and runtime['inference'] == protocol()['inference'] and runtime['inference_sources_verified'] == INFERENCE_SOURCE_HASHES and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False and runtime['cudnn_deterministic'] is True, 'Runtime/inference declarations differ')
    import cv2
    for row in inputs['images']:
        raster = cv2.imread(str(checked(work / 'images' / (row['id'] + '.png'), row['image_sha256'])), cv2.IMREAD_COLOR)
        need(raster is not None and raster.shape == (720, 1280, 3), 'Verification image differs')
        for gain in GAINS:
            _, receipt = transform(raster, gain)
            need(receipt == photometry[gain][row['id']], 'Pixel hash or clipping replay differs')
    frozen(work / 'verification.json', encoded({'status': 'passed', 'archive_sha256': sha(target), 'all_returned_scores_and_identity_gates_replayed': True, 'photometry_recomputed_from_verified_originals': True, 'fresh_inference_in_this_verification': False, 'interpretation_allowed': passed}))
    print('Verified R78 return:', target, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'run', 'verify'))
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--source-commit', required=True)
    p.add_argument('--script-sha256', required=True)
    p.add_argument('--device', choices=('cpu', '0'), default='0')
    args = p.parse_args()
    root, work, cache = (p.resolve() for p in (args.root, args.work, args.cache_dir))
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a) for a, b in ((root, work), (root, cache), (work, cache))), 'Keep source, work and cache separate')
    source = source_identity(root, args.source_commit, args.script_sha256)
    if args.action == 'prepare': return prepare(work, cache, source)
    need(read(work / 'source.json') == source, 'Prepared source identity differs')
    return run(work, source, args.device) if args.action == 'run' else verify(work, source)


if __name__ == '__main__':
    main()
