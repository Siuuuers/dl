#!/usr/bin/env python3
"""R81: fixed, annotation-free spatial value curves on four existing checkpoints."""
import argparse
import ast
import gzip
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from zipfile import ZipFile

sys.dont_write_bytecode = True
import run_intensity_probe_r78 as prior
from run_training_label_comparison_r61 import checked, digest, encoded, frozen, need, read, sha, write_zip

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'baomai-spatial-value-probe-r81'
PROTOCOL_PATH = 'docs/thesis/evidence/spatial-value-probe-r81/protocol.json'
INHERITED_SOURCE_PATH = 'docs/thesis/evidence/intensity-probe-r78-return/source.json'
INHERITED_SOURCE_SHA = 'a2d155e86d61211dfe4e58089f34806e41f9786de9c4ff1ec91f2c8dd9af5383'
TREATMENTS = ('identity', 'global_curve', 'local_curve')
VIEWS = ('original', 'reflected')
ALPHA, SIGMA, KERNEL = .5, 32., (193, 193)
MASK_LOW, MASK_HIGH = .25, .75


def protocol():
    return {'schema': 'spatial-value-probe-r81-protocol-v1',
        'question': 'Do fixed global or content-based local value curves improve joint detection and lower-corner outcomes on the same development photographs?',
        'treatments': list(TREATMENTS), 'identity_treatment': 'identity',
        'parameters': {'alpha': ALPHA, 'gaussian_sigma_x_px': SIGMA, 'gaussian_sigma_y_px': SIGMA,
            'gaussian_kernel': list(KERNEL), 'gaussian_border': 'BORDER_REFLECT_101',
            'mask_low': MASK_LOW, 'mask_high': MASK_HIGH, 'mask': 'u=clip((0.75-L)/0.5,0,1); m=3*u**2-2*u**3'},
        'transform': {'input': 'Original 1280x720 uint8 BGR; I=image.astype(float64)/255; V=max(I,axis=2).',
            'identity': 'Bypass the curve and return an independent contiguous uint8 copy.',
            'global_curve': 'g=1+0.5*(1-V), shared by all three channels.',
            'local_curve': 'L=cv2.GaussianBlur(V,(193,193),sigmaX=32,sigmaY=32,borderType=cv2.BORDER_REFLECT_101); g=1+0.5*m*(1-V), shared by all channels.',
            'quantization': 'Assert 0<=255*g*I<=255, then np.rint(255*g*I).astype(uint8) once; round-to-nearest-even; no output clipping.',
            'reflection': 'Generate each treatment once in original image coordinates, then form a contiguous horizontal reflection of that uint8 raster. Do not re-estimate the mask for the reflected view.',
            'annotation_access': False, 'image_geometry_changed': False,
            'parameter_selection': 'Fixed engineering choices declared before R81 detection outcomes; no tuning, learned enhancer, histogram equalization, gamma correction, mask labels or fixed lower-image gate.',
            'relation_to_literature': 'A common-channel value curve uses the I+alpha*I*(1-I) shape discussed by Zero-DCE for V. It is not the Zero-DCE network or learned per-channel curves, and the Gaussian mask is not LIME illumination refinement.'},
        'image_geometry': [1280, 720], 'views': list(VIEWS), 'returns': prior.RETURNS,
        'inference': prior.protocol()['inference'], 'scoring': prior.protocol()['scoring'],
        'references': prior.protocol()['references'], 'identity_tolerances': prior.TOLERANCES,
        'identity_gate': prior.protocol()['identity_gate'],
        'inference_calls': {'identity': 160, 'nonidentity': 320, 'total_if_gate_passes': 480},
        'call_order': 'All four identity checkpoints first, then checkpoint order r76_native_decay,r76_constant_many,r77_native_decay,r77_constant_many; global_curve before local_curve, sorted image IDs, original before reflected.',
        'packages': prior.PINNED_PACKAGES, 'inference_source_sha256': prior.INFERENCE_SOURCE_HASHES,
        'inherited_source': {'path': INHERITED_SOURCE_PATH, 'sha256': INHERITED_SOURCE_SHA,
            'commit': 'b5e4ab659c66a6632acf7d7ff1b7fece14e3c289',
            'require_every_inherited_file_hash': True, 'scoring_adapter': 'Only the identity treatment key is mapped to R78 internal baseline 1.0 for unchanged measure(); result keys are restored explicitly.'},
        'photometry': 'Original/treatment/reflection byte hashes; float64 V,L,mask,gain hashes; range, changed-pixel, maximum increment, black/highlight endpoint, common-gain and post-quantization channel-share diagnostics. Quantiles use NumPy linear interpolation. These are encoded pixel values, not calibrated physical illumination.',
        'training': False, 'automatic_promotion': False, 'development_only': True,
        'interpretation': 'A bounded appearance intervention on 20 repeatedly reused development photographs and four fixed checkpoints. Compare misses, extras, duplicate extras, returned/eligible pairs and 5/10px corner accuracy jointly. The local recipe also reduces overall enhancement strength; global-versus-local compares complete fixed recipes and does not isolate spatial placement from strength. Changes do not establish a cause of natural misses, physical illumination, new-capture generalization, temporal stability or a deployment policy.'}


def source_files(root):
    inherited = read(checked(root / INHERITED_SOURCE_PATH, INHERITED_SOURCE_SHA))
    for relative, identity in inherited['files_sha256'].items(): checked(root / relative, identity)
    pending = {Path(__file__).name, 'build_spatial_value_probe_r81_notebook.py', 'validate_spatial_value_probe_r81.py'}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen: continue
        path = root / 'scripts' / name
        need(path.is_file(), 'Missing source: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            pending.update(module.split('.')[0] + '.py' for module in modules if (root / 'scripts' / (module.split('.')[0] + '.py')).is_file())
    return {**inherited['files_sha256'], **{'scripts/' + name: sha(root / 'scripts' / name) for name in sorted(seen)},
        INHERITED_SOURCE_PATH: INHERITED_SOURCE_SHA, PROTOCOL_PATH: sha(root / PROTOCOL_PATH)}


def source_identity(root, commit, driver_sha):
    need(root == ROOT and re.fullmatch('[0-9a-f]{40}', commit or '') and re.fullmatch('[0-9a-f]{64}', driver_sha or ''), 'Full published source identities required')
    need(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == commit, 'Wrong source commit')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip(), 'Changed source preserved; use a fresh pinned checkout')
    checked(Path(__file__), driver_sha)
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published protocol differs')
    return {'commit': commit, 'driver_sha256': driver_sha, 'files_sha256': source_files(root)}


def distribution(values):
    import numpy as np
    levels = (.05, .25, .5, .75, .95)
    return {'minimum': float(np.min(values)), 'maximum': float(np.max(values)), 'mean': float(np.mean(values)),
        'quantiles': {str(q): float(value) for q, value in zip(levels, np.quantile(values, levels, method='linear'))}}


def transform(image, treatment):
    """Only original pixels enter this function; no boxes, points or predictions."""
    import cv2
    import numpy as np
    need(isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.shape == (720, 1280, 3), 'Expected original 1280x720 uint8 BGR array')
    need(treatment in TREATMENTS, 'Unknown fixed treatment')
    normalized = image.astype(np.float64) / 255.
    value = normalized.max(axis=2)
    illumination = None
    if treatment == 'local_curve':
        illumination = cv2.GaussianBlur(value, KERNEL, sigmaX=SIGMA, sigmaY=SIGMA, borderType=cv2.BORDER_REFLECT_101)
        u = np.clip((MASK_HIGH - illumination) / (MASK_HIGH - MASK_LOW), 0., 1.)
        mask = 3. * u**2 - 2. * u**3
    else:
        mask = np.full(value.shape, 0. if treatment == 'identity' else 1., dtype=np.float64)
    gain = 1. + ALPHA * mask * (1. - value)
    scaled = 255. * gain[..., None] * normalized
    need(np.isfinite(scaled).all() and scaled.min() >= 0. and scaled.max() <= 255., 'Value curve outside uint8 range; output clipping is forbidden')
    need(mask.min() >= 0. and mask.max() <= 1. and gain.min() >= 1. and gain.max() <= 1.5, 'Mask/gain range differs')
    output = np.ascontiguousarray(image.copy() if treatment == 'identity' else np.rint(scaled).astype(np.uint8))
    need(np.all(output >= image), 'A fixed brightening curve lowered a channel')
    need(np.array_equal(output[value == 0.], image[value == 0.]) and np.array_equal(output[value == 1.], image[value == 1.]), 'Black or maximum-value endpoint changed')
    delta = output.astype(np.int16) - image.astype(np.int16)
    # Cross-products avoid undefined ratios for zero-valued channels.
    continuous = gain[..., None] * normalized
    ratio_error = max(float(np.max(np.abs(continuous[..., a] * normalized[..., b] - continuous[..., b] * normalized[..., a]))) for a, b in ((0, 1), (0, 2), (1, 2)))
    nonblack = value > 0.
    before_share = normalized[nonblack] / normalized[nonblack].sum(axis=1, keepdims=True)
    after = output[nonblack].astype(np.float64)
    share_error = float(np.max(np.abs(before_share - after / after.sum(axis=1, keepdims=True)))) if len(after) else 0.
    hashes = {name: digest(np.ascontiguousarray(values, dtype='<f8').tobytes()) for name, values in {'value': value, 'mask': mask, 'gain': gain, **({'illumination': illumination} if illumination is not None else {})}.items()}
    receipt = {'treatment': treatment, 'pixels': int(value.size), 'channels': int(image.size),
        'decoded_bgr_sha256': digest(image.tobytes()), 'transformed_bgr_sha256': digest(output.tobytes()),
        'reflected_bgr_sha256': digest(np.ascontiguousarray(output[:, ::-1]).tobytes()),
        'float64_little_endian_sha256': hashes, 'continuous_channel_range': [float(scaled.min()), float(scaled.max())],
        'output_channel_range': [int(output.min()), int(output.max())], 'hard_clipping_applied': False,
        'changed_pixels': int(np.any(delta != 0, axis=2).sum()), 'changed_pixel_fraction': float(np.any(delta != 0, axis=2).mean()),
        'changed_channels': int((delta != 0).sum()), 'maximum_channel_increment': int(delta.max()),
        'mean_channel_increment': float(delta.mean()), 'black_pixels': int((value == 0.).sum()),
        'maximum_value_pixels': int((value == 1.).sum()), 'black_pixels_preserved': True, 'maximum_value_pixels_preserved': True,
        'common_gain_crossproduct_max_abs_error': ratio_error,
        'maximum_channel_share_change_after_quantization': share_error,
        'value': distribution(value), 'mask': {**distribution(mask), 'zero_fraction': float((mask == 0.).mean()), 'one_fraction': float((mask == 1.).mean())},
        'gain': distribution(gain), 'illumination': distribution(illumination) if illumination is not None else None}
    return output, receipt


def measure(references, native):
    """Explicit key adapter around unchanged R78 scoring; no global mutation."""
    adapted = {('1.0' if key == 'identity' else key): value for key, value in native.items()}
    result, details = prior.measure(references, adapted)
    def restore(mapping):
        return {('identity' if key == '1.0' else key): value for key, value in mapping.items()}
    result['baseline_arm'] = 'identity'
    for name in ('references', 'paired_changes', 'detection_changes'):
        result[name] = {reference: restore(arms) for reference, arms in result[name].items()}
    for name in ('native-predictions', 'predictions', 'suppression', 'associations'): details[name] = restore(details[name])
    for name in ('per-image', 'cases'): details[name] = {reference: restore(arms) for reference, arms in details[name].items()}
    return result, details


def analyze(inputs, native):
    need(set(native) == set(inputs['expected']) and all('identity' in arms for arms in native.values()), 'Checkpoint/control membership differs')
    gates = {key: prior.baseline_gate(inputs['references'], expected, native[key]['identity']) for key, expected in inputs['expected'].items()}
    passed = all(gate['passed'] for gate in gates.values())
    need(all(set(arms) == (set(TREATMENTS) if passed else {'identity'}) for arms in native.values()), 'Treatment membership or failed-control handling differs')
    measurements, details = {}, {}
    if passed:
        for key, arms in native.items(): measurements[key], details[key] = measure(inputs['references'], arms)
    return gates, measurements, details


def expected_calls(inputs, passed):
    identities = sorted(row['id'] for row in inputs['images'])
    controls = [[key, 'identity', view, identity] for key in inputs['expected'] for identity in identities for view in VIEWS]
    treatments = [[key, treatment, view, identity] for key in inputs['expected'] for treatment in TREATMENTS[1:] for identity in identities for view in VIEWS]
    return controls + (treatments if passed else [])


def run(work, source, device):
    if (work / (PREFIX + '-results.zip')).exists(): return verify(work, source)
    for package, version in prior.PINNED_PACKAGES.items(): need(md.version(package) == version, 'Package version differs: ' + package)
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from partial_classification_r51 import verify_native_sources
    verify_native_sources()
    package_root = Path(importlib.util.find_spec('ultralytics').origin).parent
    for relative, identity in prior.INFERENCE_SOURCE_HASHES.items(): checked(package_root / relative, identity)
    need(device == 'cpu' or torch.cuda.is_available(), 'Requested GPU unavailable')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    payload = prior.prepared_inputs(work)
    inputs = prior.load_inputs(payload)
    images, transformed, photometry = {}, {}, {}
    start = time.perf_counter()
    for row in inputs['images']:
        image = cv2.imread(str(checked(work / 'images' / (row['id'] + '.png'), row['image_sha256'])), cv2.IMREAD_COLOR)
        need(image is not None and image.shape == (720, 1280, 3) and image.dtype == np.uint8, 'Decoded image differs')
        images[row['id']] = image
        for treatment in TREATMENTS:
            transformed.setdefault(treatment, {})[row['id']], photometry.setdefault(treatment, {})[row['id']] = transform(image, treatment)
    runtime = {'python': platform.python_version(), 'platform': platform.platform(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'device': device, 'gpu': torch.cuda.get_device_name(0) if device != 'cpu' else None,
        'packages': {name: md.version(name) for name in (*prior.PINNED_PACKAGES, 'torchvision')},
        'torch_threads': torch.get_num_threads(), 'opencv_threads': cv2.getNumThreads(), 'opencv_optimized': cv2.useOptimized(),
        'tf32': False, 'cudnn_benchmark': False, 'cudnn_deterministic': True, 'inference': protocol()['inference'],
        'inference_sources_verified': prior.INFERENCE_SOURCE_HASHES, 'transform_and_receipt_seconds': time.perf_counter() - start}
    native, calls, models = {}, [], {}
    inference_start = time.perf_counter()
    def infer(key, treatments):
        name, arm = key.split('_', 1)
        model = YOLO(str(checked(work / 'models' / (key + '.pt'), prior.RETURNS[name]['models'][arm])))
        prior.check_loaded_pose_model(model)
        head = model.model.model[-1]
        need(type(head).__name__ == 'Pose26' and head.nc == 1 and head.reg_max == 1, 'Native model architecture differs')
        models[key] = prior.RETURNS[name]['models'][arm]
        for treatment in treatments:
            native.setdefault(key, {})[treatment] = {'original': {}, 'reflected': {}}
            for identity in sorted(images):
                array = transformed[treatment][identity]
                for view, raster in (('original', array), ('reflected', np.ascontiguousarray(array[:, ::-1]))):
                    prediction = model.predict(source=raster, device=device, conf=.25, **prior.INFERENCE)[0]
                    need(not model.predictor.model.end2end and not model.predictor.model.fp16 and tuple(prediction.orig_shape) == (720, 1280), 'Ordinary one2many FP32/original geometry differs')
                    native[key][treatment][view][identity] = prior._prediction_records(prediction)
                    calls.append([key, treatment, view, identity])
            print(key, treatment, 'complete', flush=True)
        del model
        if device != 'cpu': torch.cuda.empty_cache()
    for key in inputs['expected']: infer(key, ('identity',))
    gates = {key: prior.baseline_gate(inputs['references'], expected, native[key]['identity']) for key, expected in inputs['expected'].items()}
    if all(gate['passed'] for gate in gates.values()):
        print('All 160 identity controls passed; running the two fixed value curves.', flush=True)
        for key in inputs['expected']: infer(key, TREATMENTS[1:])
    else: print('Identity control failed; no treatment inference was run.', flush=True)
    runtime['inference_and_control_gate_seconds'] = time.perf_counter() - inference_start
    for identity, image in images.items(): need(digest(image.tobytes()) == photometry['identity'][identity]['decoded_bgr_sha256'], 'Original pixels mutated')
    for treatment, values in transformed.items():
        for identity, image in values.items(): need(digest(image.tobytes()) == photometry[treatment][identity]['transformed_bgr_sha256'], 'Treatment pixels mutated during inference')
    gates, measurements, details = analyze(inputs, native)
    valid = all(gate['passed'] for gate in gates.values())
    need(calls == expected_calls(inputs, valid), 'Inference call order differs')
    summary = {'schema': 'spatial-value-probe-r81-result-v1', 'status': 'completed' if valid else 'blocked_identity',
        'interpretation_allowed': valid, 'training': False, 'fresh_inference': True, 'automatic_promotion': False, 'development_only': True,
        'model_sha256': models, 'treatments': list(TREATMENTS), 'inference_calls': len(calls), 'measurement': measurements, 'interpretation': protocol()['interpretation']}
    files = {'summary.json': encoded(summary), 'protocol.json': encoded(protocol()), 'source.json': encoded(source),
        'runtime.json': encoded(runtime), 'photometry.json': encoded(photometry), 'calls.json': encoded(calls), 'baseline-gates.json': encoded(gates),
        'native-predictions.json.gz': gzip.compress(encoded(native), mtime=0), 'replay-details.json.gz': gzip.compress(encoded(details), mtime=0),
        **{'inputs/' + key: value for key, value in payload.items()}}
    for relative, identity in source['files_sha256'].items(): files['source/' + relative] = checked(ROOT / relative, identity).read_bytes()
    files['inventory.json'] = encoded({key: {'bytes': len(value), 'sha256': digest(value)} for key, value in files.items()})
    write_zip(work / (PREFIX + '-results.zip'), files)
    frozen(work / 'summary.json', encoded(summary))
    return verify(work, source)


def verify(work, source):
    target = work / (PREFIX + '-results.zip')
    with ZipFile(target) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        inventory = json.loads(files['inventory.json'])
        need(archive.testzip() is None and len(archive.namelist()) == len(files) and set(files) == set(inventory) | {'inventory.json'}, 'Result ZIP membership/CRC differs')
    need(inventory == {key: {'bytes': len(value), 'sha256': digest(value)} for key, value in files.items() if key != 'inventory.json'}, 'Result inventory differs')
    need(json.loads(files['source.json']) == source and json.loads(files['protocol.json']) == protocol(), 'Returned source/protocol differs')
    for relative, identity in source['files_sha256'].items(): need(digest(files['source/' + relative]) == identity, 'Returned source file differs')
    inputs = prior.load_inputs({key.removeprefix('inputs/'): value for key, value in files.items() if key.startswith('inputs/')})
    native = json.loads(gzip.decompress(files['native-predictions.json.gz']))
    gates, measurements, details = analyze(inputs, native)
    need(json.loads(files['baseline-gates.json']) == gates and json.loads(gzip.decompress(files['replay-details.json.gz'])) == details, 'Gate/details replay differs')
    summary = json.loads(files['summary.json'])
    passed = all(gate['passed'] for gate in gates.values())
    calls = json.loads(files['calls.json'])
    need(calls == expected_calls(inputs, passed), 'Inference count, membership or control-before-treatment order differs')
    need(summary['measurement'] == measurements and summary['interpretation_allowed'] == passed and summary['status'] == ('completed' if passed else 'blocked_identity') and summary['inference_calls'] == len(calls), 'Summary replay differs')
    need(summary['model_sha256'] == {name + '_' + arm: row['models'][arm] for name, row in prior.RETURNS.items() for arm in prior.ARMS}
         and summary['treatments'] == list(TREATMENTS) and summary['training'] is False and summary['automatic_promotion'] is False
         and summary['fresh_inference'] is True and summary['development_only'] is True, 'Model/experiment declaration differs')
    photometry = json.loads(files['photometry.json'])
    need(set(photometry) == set(TREATMENTS) and all(set(rows) == {row['id'] for row in inputs['images']} for rows in photometry.values()), 'Photometry membership differs')
    runtime = json.loads(files['runtime.json'])
    need(all(runtime['packages'][name] == version for name, version in prior.PINNED_PACKAGES.items()) and runtime['inference'] == protocol()['inference']
         and runtime['inference_sources_verified'] == prior.INFERENCE_SOURCE_HASHES and runtime['tf32'] is False
         and runtime['cudnn_benchmark'] is False and runtime['cudnn_deterministic'] is True, 'Runtime/inference declarations differ')
    import cv2
    for row in inputs['images']:
        raster = cv2.imread(str(checked(work / 'images' / (row['id'] + '.png'), row['image_sha256'])), cv2.IMREAD_COLOR)
        need(raster is not None and raster.shape == (720, 1280, 3), 'Verification image differs')
        for treatment in TREATMENTS:
            _, receipt = transform(raster, treatment)
            need(receipt == photometry[treatment][row['id']], 'Pixel, mask, gain or photometry replay differs')
    frozen(work / 'verification.json', encoded({'status': 'passed', 'archive_sha256': sha(target),
        'all_returned_scores_and_identity_gates_replayed': True, 'photometry_recomputed_from_verified_originals': True,
        'inherited_sources_unchanged': True, 'fresh_inference_in_this_verification': False, 'interpretation_allowed': passed}))
    print('Verified R81 return:', target, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'verify'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--script-sha256', required=True)
    parser.add_argument('--device', choices=('cpu', '0'), default='0')
    args = parser.parse_args()
    root, work, cache = (path.resolve() for path in (args.root, args.work, args.cache_dir))
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a) for a, b in ((root, work), (root, cache), (work, cache))), 'Keep source, work and cache separate')
    source = source_identity(root, args.source_commit, args.script_sha256)
    if args.action == 'prepare': return prior.prepare(work, cache, source)
    need(read(work / 'source.json') == source, 'Prepared source identity differs')
    return run(work, source, args.device) if args.action == 'run' else verify(work, source)


if __name__ == '__main__':
    main()
