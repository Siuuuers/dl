#!/usr/bin/env python3
"""R82: capture the four current checkpoints' original-view proposal stages."""
import argparse
import ast
from collections import Counter
import gzip
import importlib.metadata as md
import importlib.util
import io
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from zipfile import ZipFile

sys.dont_write_bytecode = True
import numpy as np
import diagnose_current_proposals_r69 as capture
import run_spatial_value_probe_r81 as previous
from run_training_label_comparison_r61 import checked, digest, encoded, frozen, need, read, sha, write_zip

prior = previous.prior
ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'baomai-current-proposals-r82'
PROTOCOL_PATH = 'docs/thesis/evidence/current-proposals-r82/protocol.json'
COMPANION_SCRIPT = 'scripts/replay_current_corner_rule_r82.py'
COMPANION_PROTOCOL = 'docs/thesis/evidence/current-corner-rule-r82/protocol.json'
R81 = 'docs/thesis/evidence/spatial-value-probe-r81-return/'
BASELINE_FILES = {
    'source.json': '750813e29bb817cf1deb29da6591ee0613e2f9bd2a7bb359bf3a404be01a2eb8',
    'native-predictions.json.gz': '2f1eee6f77ae9ce218844185672930f5fcf7d22ca0d2d1c238de24f07d096e68',
    'summary.json': 'ab941667bced36168bd558a6bc4236da590298c902483058a8b20c9120a1e60a',
    'photometry.json': '279b2cc1137552af243ba12afa89b636d8ad2f0ea4471df14ad422b2761aa2b6',
    'runtime.json': 'ae7d6403df8c0400771c77cc7f2cc4a592bc4ebf6e282c1a422856d2ae05a0ac',
    'replay-details.json.gz': '209e934dbd11b6ed5064d117f421d1fa33a0fffb2ab0b5799d9ca846e785fab5'}
INHERITED_CAPTURE = {
    'scripts/diagnose_current_proposals_r69.py': '5e6e6a89e89e5f47adf513fa47dc79028895d0a06133cdbf685850cc1cec4b3b',
    'scripts/analyze_proposal_stages_r63.py': '0dd585cb7d957dcd599c0f40fbbf8fcc1ffc85c9bf98f98307eb0c799f29f15b',
    'scripts/replay_front_confidence_r51.py': '97828d8423f6b4f693a36c42bc23d1b868540bdfa6b75bfaf42373cffc5ba8c0',
    'scripts/analyze_partial_detection_r68.py': '18a2f0f35d051d87fb158c3a0908e461cf85c420b8f02b59ebb42574984f2d5a'}
KEYS = tuple(name + '_' + arm for name in prior.RETURNS for arm in prior.ARMS)
STAGES = ('decoded', 'above_confidence', 'native_nms', 'postclip')
LOST_STAGES = ('no_iou_eligible_decoded_box', 'confidence_gate', 'native_nms', 'postclip_suppression', 'retained_assignment_contention')


def protocol():
    return {'schema': 'current-proposals-r82-protocol-v1', 'status': 'Fixed before current-checkpoint proposal collection',
        'checkpoints': {name + '_' + arm: row['models'][arm] for name, row in prior.RETURNS.items() for arm in prior.ARMS},
        'photographs': 20, 'image_geometry': [1280, 720], 'views': ['original'], 'image_predict_calls': 80,
        'device': 'cpu', 'torch_threads': 4, 'precision': 'float32', 'inference': prior.protocol()['inference'],
        'decoded_shape': [1, 11, 19320], 'input_shape': [1, 3, 736, 1280], 'padding_ltrb': [0, 8, 0, 8],
        'setup_forwards': 'No explicit dummy-image prediction. Observe actual fused-backend forward calls; the pinned native CPU warmup imports torchvision but executes zero setup forwards. Any setup forward is logged separately and rejected by this fixed 80-forward protocol.',
        'capture': 'Clone the complete ordinary FP32 pose output immediately before unchanged native postprocessing; do not alter model outputs, confidence, suppression, image values or coordinates.',
        'identity_gate': 'Every original-view native record, in order, including all box coordinates, scores, classes and both corner triplets, must serialize exactly like the corresponding R81 CPU identity record. Numeric tolerances cannot substitute for exact equality. All original R78 decision gates also run, reusing unchanged R81 reflected records solely for context; no reflected raw pool is collected.',
        'baseline_files_sha256': {R81 + name: identity for name, identity in BASELINE_FILES.items()},
        'packages': prior.PINNED_PACKAGES, 'inference_source_sha256': capture.NATIVE_SOURCES,
        'inherited_capture_sha256': INHERITED_CAPTURE, 'primary_reference': 'r73', 'primary_fronts': 658,
        'scoring': prior.protocol()['scoring'], 'threshold_search': False,
        'stages': list(STAGES), 'miss_partition': list(LOST_STAGES),
        'support': 'At each fixed stage report references with any IoU>=0.50 candidate and maximum one-to-one bipartite matching. These are geometric upper bounds, not deployable detector results. Sum per-image bounds; never treat shared proposals as independent recovered fronts.',
        'cases': 'Keep all 658 reference fronts per checkpoint, 0/1/2-known-corner strata, and the exact final miss partition. For every miss retain best positive-IoU geometry, highest-confidence IoU-eligible candidate, known-corner errors and available native/postclip suppression witnesses. Zero-overlap best candidates are null. Final duplicate comparisons retain both reference overlaps and mutual prediction overlap.',
        'raw_storage': 'Four separate losslessly compressed NPZ files, 20 full FP32 arrays per checkpoint, with member and tensor hashes. The compact result ZIP references their hashes and never embeds or duplicates those raw files. Published source/baseline files remain pinned external dependencies; verified reference input bytes are included.',
        'companion': {'script': COMPANION_SCRIPT, 'protocol': COMPANION_PROTOCOL,
            'condition': 'Run only after all current trace controls pass; fixed current-checkpoint corner-rule replay uses cached outputs and zero additional forwards.'},
        'fresh_inference': True, 'training': False, 'optimizer_updates': 0, 'automatic_promotion': False, 'development_only': True,
        'interpretation': 'Stage labels describe disappearance of geometric support in this fixed computation, not the training cause, physical object identity, an optimal confidence threshold or recoverable accuracy without extras. These are the current R76/R77 checkpoints, not the older PR158/R69 checkpoint. Best candidates use annotations for diagnosis only. Twenty repeatedly used development photographs cannot establish new-capture or moving-camera temporal performance.'}


def source_files(root):
    inherited = read(checked(root / (R81 + 'source.json'), BASELINE_FILES['source.json']))['files_sha256']
    for relative, identity in {**inherited, **INHERITED_CAPTURE}.items(): checked(root / relative, identity)
    for name, identity in BASELINE_FILES.items(): checked(root / (R81 + name), identity)
    pending = {Path(__file__).name, 'build_current_proposals_r82_notebook.py', 'validate_current_proposals_r82.py', Path(COMPANION_SCRIPT).name}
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
    return {**inherited, **{'scripts/' + name: sha(root / 'scripts' / name) for name in sorted(seen)},
        **{R81 + name: identity for name, identity in BASELINE_FILES.items()},
        PROTOCOL_PATH: sha(root / PROTOCOL_PATH), COMPANION_PROTOCOL: sha(root / COMPANION_PROTOCOL)}


def source_identity(root, commit, driver_sha):
    need(root == ROOT and re.fullmatch('[0-9a-f]{40}', commit or '') and re.fullmatch('[0-9a-f]{64}', driver_sha or ''), 'Full published source identities required')
    need(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == commit, 'Wrong source commit')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip(), 'Changed source preserved; use a fresh pinned checkout')
    checked(Path(__file__), driver_sha)
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published protocol differs')
    return {'commit': commit, 'driver_sha256': driver_sha, 'files_sha256': source_files(root)}


def controls(root):
    for name, identity in BASELINE_FILES.items(): checked(root / (R81 + name), identity)
    summary = read(root / (R81 + 'summary.json'))
    need(summary['status'] == 'completed' and summary['interpretation_allowed'] and summary['model_sha256'] == protocol()['checkpoints'], 'Current baseline declarations differ')
    native = json.loads(gzip.decompress((root / (R81 + 'native-predictions.json.gz')).read_bytes()))
    need(set(native) == set(KEYS), 'Current baseline checkpoint membership differs')
    return {key: native[key]['identity'] for key in KEYS}


def identity_gates(inputs, expected, native):
    need(set(native) == set(expected) == set(KEYS), 'Checkpoint membership differs')
    gates = {}
    for key in KEYS:
        need(set(native[key]) == set(expected[key]['original']), 'Original control image membership differs')
        equality = {image: encoded(native[key][image]) == encoded(expected[key]['original'][image]) for image in sorted(native[key])}
        decision = prior.baseline_gate(inputs['references'], expected[key], {'original': native[key], 'reflected': expected[key]['reflected']})
        gates[key] = {'passed': all(equality.values()) and decision['passed'], 'exact_original_records_equal': all(equality.values()),
            'per_image_exact': equality, 'expected_original_sha256': digest(encoded(expected[key]['original'])),
            'actual_original_sha256': digest(encoded(native[key])), 'unchanged_r78_decision_gate': decision,
            'reflected_context': 'Reused R81 identity records; zero new reflected forwards or raw proposals.'}
    return gates


def collect(work, inputs):
    for package, version in prior.PINNED_PACKAGES.items(): need(md.version(package) == version, 'Package version differs: ' + package)
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.pose import PosePredictor
    from ultralytics.utils import nms
    from partial_classification_r51 import verify_native_sources
    verify_native_sources()
    package = Path(importlib.util.find_spec('ultralytics').origin).parent
    for relative, identity in capture.NATIVE_SOURCES.items(): checked(package / relative, identity)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    photometry = read(ROOT / (R81 + 'photometry.json'))['identity']

    class TracePredictor(PosePredictor):
        def setup_model(self, model, verbose=True):
            super().setup_model(model, verbose=verbose)
            # CPU backend selection resets the thread pool. Restore the fixed
            # protocol after that setup, before any model forward can occur.
            torch.set_num_threads(protocol()['torch_threads'])
            need(torch.get_num_threads() == protocol()['torch_threads'], 'CPU thread setup differs')
            backend = self.model.model
            need(str(self.model.device) == 'cpu' and not self.model.end2end and not self.model.fp16, 'Expected ordinary FP32 CPU backend')
            need(not any(module.training for module in backend.modules()), 'Actual fused backend is not fully in eval mode')
            self.state_before = capture.state_hash(backend)
            self.forward_kinds = []
            self.forward_threads = []
            def record_forward(module, args):
                threads = torch.get_num_threads()
                need(threads == protocol()['torch_threads'], 'CPU thread count differs before model forward')
                self.forward_threads.append(threads)
                self.forward_kinds.append('image' if self.done_warmup else 'setup')
            self.forward_hook = backend.register_forward_pre_hook(record_forward)
        def postprocess(self, preds, tensor, originals, **kwargs):
            raw = preds[0] if isinstance(preds, (tuple, list)) else preds
            self.decoded_trace = (raw.detach().clone(), tensor, originals)
            return super().postprocess(preds, tensor, originals, **kwargs)

    native, traces, manifest, calls, states = {}, {}, {}, [], {}
    start = time.perf_counter()
    for key in KEYS:
        weights = checked(work / 'models' / (key + '.pt'), protocol()['checkpoints'][key])
        model = YOLO(str(weights))
        prior.check_loaded_pose_model(model)
        native[key], traces[key], members = {}, {}, {}
        for row in sorted(inputs['images'], key=lambda row: row['id']):
            identity = row['id']
            image = cv2.imread(str(checked(work / 'images' / (identity + '.png'), row['image_sha256'])), cv2.IMREAD_COLOR)
            need(image is not None and image.shape == (720, 1280, 3) and image.dtype == np.uint8, 'Decoded original differs')
            image = np.ascontiguousarray(image.copy())
            need(digest(image.tobytes()) == photometry[identity]['decoded_bgr_sha256'], 'R81 decoded control pixels differ')
            started = time.perf_counter()
            result = model.predict(source=image, predictor=TracePredictor, device='cpu', conf=.25, **prior.INFERENCE)[0]
            elapsed = time.perf_counter() - started
            predictor = model.predictor
            raw, tensor, originals = predictor.decoded_trace
            array = raw.cpu().numpy().copy()
            need(array.dtype == np.float32 and array.shape == (1, 11, 19320) and list(tensor.shape) == [1, 3, 736, 1280] and np.isfinite(array).all(), 'Decoded/input tensor differs')
            need(np.all((array[0, 4] >= 0.) & (array[0, 4] <= 1.)), 'Decoded score range differs')
            detections, kept = nms.non_max_suppression(raw.clone(), conf_thres=.25, iou_thres=.70, classes=None,
                agnostic=False, max_det=300, nc=1, end2end=False, rotated=False, return_idxs=True)
            anchors = [int(value) for value in kept[0].tolist()]
            primary = prior._prediction_records(result)
            need(prior._prediction_records(predictor.construct_results([value.clone() for value in detections], tensor, originals)[0]) == primary, 'Native NMS reconstruction differs')
            boxes = capture.stages.input_boxes(array)
            need(capture.stages.prediction_records(array, boxes, anchors) == primary, 'Independent coordinate reconstruction differs')
            suppressed, ties = capture.native_rank_trace(boxes, array[0, 4], anchors)
            _, audit = capture.postclip_nms(primary)
            above = np.flatnonzero(array[0, 4] > .25)
            stream = io.BytesIO(); np.save(stream, array, allow_pickle=False)
            member = identity + '.npy'; members[member] = stream.getvalue()
            native[key][identity] = primary
            traces[key][identity] = {'image_sha256': row['image_sha256'], 'original_bgr_sha256': digest(image.tobytes()),
                'input_tensor_sha256': digest(tensor.cpu().numpy().tobytes()), 'input_shape': list(tensor.shape),
                'decoded_member': member, 'decoded_member_sha256': digest(members[member]), 'decoded_tensor_sha256': digest(array.tobytes()),
                'decoded_shape': list(array.shape), 'decoded_dtype': str(array.dtype),
                'descending_confident_anchor_indices': above[np.argsort(-array[0, 4, above], kind='stable')].tolist(),
                'native_anchor_indices': anchors, 'native_suppression': {str(index): value for index, value in suppressed.items()},
                'native_equal_maximum_choices': ties, 'postclip_anchor_indices': [anchors[index-1] for index in audit['retained_primary_prediction_ids']],
                'postclip_audit': audit, 'native_candidate_cap_reached': len(above) >= 30000, 'native_output_cap_reached': len(anchors) >= 300,
                'forward_seconds': elapsed}
            need(digest(image.tobytes()) == photometry[identity]['decoded_bgr_sha256'], 'Original pixels mutated')
            calls.append([key, 'original', identity])
        predictor = model.predictor
        after = capture.state_hash(predictor.model.model)
        need(after == predictor.state_before, 'Actual fused inference state changed')
        counts = dict(Counter(predictor.forward_kinds))
        need(counts == {'image': 20}, 'Expected 20 image forwards and zero setup forwards per checkpoint')
        states[key] = {'fused_state_sha256': after, 'frozen_fused_state_unchanged': True, 'image_forwards': counts.get('image', 0), 'setup_forwards': counts.get('setup', 0), 'forward_torch_threads': predictor.forward_threads}
        predictor.forward_hook.remove()
        checked(weights, protocol()['checkpoints'][key])
        path = work / ('decoded-' + key + '.npz')
        capture.fixed_zip(path, members)
        manifest[key] = {'filename': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path), 'arrays': 20,
            'uncompressed_tensor_bytes': 20 * 11 * 19320 * 4, 'dtype': 'float32', 'quantization': 'none'}
        del model
        print(key, '20 original views captured; setup forwards 0', flush=True)
    runtime = {'python': platform.python_version(), 'platform': platform.platform(), 'device': 'cpu', 'torch': torch.__version__,
        'packages': {name: md.version(name) for name in (*prior.PINNED_PACKAGES, 'torchvision')}, 'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(), 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_benchmark': False, 'cudnn_deterministic': True, 'tf32': False, 'inference': protocol()['inference'],
        'inference_sources_verified': capture.NATIVE_SOURCES, 'fused_states': states, 'capture_seconds': time.perf_counter() - start,
        'native_nms_operator': 'torchvision.ops.nms', 'setup_forwards': sum(value['setup_forwards'] for value in states.values()), 'image_forwards': len(calls)}
    return native, traces, manifest, calls, runtime


def candidate(key, raw, trace, image, index, target):
    value = capture.candidate_record(raw, trace, 'original', image, index, target)
    if value is not None: value['candidate_id'] = key + '/' + value['candidate_id']
    return value


def analyze_image(key, image, gold, raw, trace, primary):
    final, audit = capture.postclip_nms(primary)
    need(audit == trace['postclip_audit'], 'Postclip lineage replay differs')
    _, scored, _ = capture.report({image: gold}, {image: final})
    score = scored[image]
    overlaps = capture.stages.iou_matrix(capture.mapped_boxes(raw, 'original'), gold)
    need(np.isfinite(overlaps).all(), 'Nonfinite reference overlap')
    native_ids, final_ids = trace['native_anchor_indices'], trace['postclip_anchor_indices']
    matches = {row['gold_index']: row for row in score['matches']}
    rows, misses, duplicates = [], [], []
    for gi, target in enumerate(gold):
        eligible = np.flatnonzero(overlaps[:, gi] >= .5).tolist()
        above = [index for index in eligible if raw[0, 4, index] > .25]
        remaining_native = [index for index in eligible if index in native_ids]
        remaining_final = [index for index in eligible if index in final_ids]
        stage = 'matched' if gi in matches else 'no_iou_eligible_decoded_box' if not eligible else 'confidence_gate' if not above else 'native_nms' if not remaining_native else 'postclip_suppression' if not remaining_final else 'retained_assignment_contention'
        row = {'checkpoint': key, 'reference': 'r73', 'image': image, 'reference_index': gi, 'reference_id': f'r73/{image}/R{gi+1:03d}',
            'known_corners': sum(point[2] == 2 for point in target['keypoints']), 'stage': stage,
            'eligible_counts': dict(zip(STAGES, map(len, (eligible, above, remaining_native, remaining_final)))),
            'matched_anchor_index': final_ids[matches[gi]['prediction_index']] if gi in matches else None}
        rows.append(row)
        if stage == 'matched': continue
        best_iou = float(np.max(overlaps[:, gi]))
        best = max(np.flatnonzero(overlaps[:, gi] == best_iou).tolist(), key=lambda index: (float(raw[0, 4, index]), -index)) if best_iou > 0 else None
        highest = max(eligible, key=lambda index: (float(raw[0, 4, index]), -index)) if eligible else None
        witnesses = []
        for index in above:
            if index in native_ids: continue
            witness = trace['native_suppression'][str(index)]
            witnesses.append({'candidate': candidate(key, raw, trace, image, index, target),
                'suppressor': candidate(key, raw, trace, image, witness['suppressor'], target), 'pair_iou_before_clip_fp32': witness['pair_iou_fp32']})
        clipped = []
        for removal in audit['suppressed_predictions']:
            index = native_ids[removal['primary_prediction_id'] - 1]
            if index in eligible:
                suppressor = native_ids[removal['suppressor_primary_prediction_id'] - 1]
                clipped.append({'candidate': candidate(key, raw, trace, image, index, target),
                    'suppressor': candidate(key, raw, trace, image, suppressor, target), 'pair_iou_after_clip': removal['postclip_prediction_iou']})
        misses.append({**row, 'target': target, 'best_positive_iou': best_iou, 'best_geometry_candidate': candidate(key, raw, trace, image, best, target),
            'highest_confidence_eligible_candidate': candidate(key, raw, trace, image, highest, target),
            'eligible_anchor_indices': dict(zip(STAGES, (eligible, above, remaining_native, remaining_final))),
            'native_suppression_witnesses': witnesses, 'postclip_suppression_witnesses': clipped})
    for pi in score['duplicate_prediction_indices']:
        partners = []
        for match in score['matches']:
            gi, mi = match['gold_index'], match['prediction_index']
            target = gold[gi]
            overlap = capture._box_iou(final[pi]['bbox_xyxy'], target['bbox_xyxy'])
            if overlap >= .5:
                partners.append({'reference_id': f'r73/{image}/R{gi+1:03d}', 'matched_prediction_index': mi,
                    'matched_anchor_index': final_ids[mi], 'matched_prediction': final[mi], 'duplicate_reference_iou': overlap,
                    'matched_reference_iou': match['iou'], 'prediction_pair_iou': capture._box_iou(final[pi]['bbox_xyxy'], final[mi]['bbox_xyxy']),
                    'duplicate_known_corner_outcomes': capture.known_corner_outcomes(target, final[pi]),
                    'matched_known_corner_outcomes': capture.known_corner_outcomes(target, final[mi])})
        need(partners, 'Duplicate lacks a matched-reference witness')
        duplicates.append({'checkpoint': key, 'image': image, 'prediction_index': pi, 'anchor_index': final_ids[pi], 'prediction': final[pi], 'competitors': partners})
    coverage = {stage: capture.stages.eligibility_graph(overlaps, indices) for stage, indices in zip(STAGES,
        (range(raw.shape[2]), trace['descending_confident_anchor_indices'], native_ids, final_ids))}
    return rows, misses, duplicates, coverage


def analyze(work, inputs, native, traces, manifest):
    cases, misses, duplicates, coverage_rows, models = [], [], [], [], {}
    for key in KEYS:
        descriptor = manifest[key]
        path = checked(work / descriptor['filename'], descriptor['sha256'])
        need(path.stat().st_size == descriptor['bytes'], 'Raw archive length differs')
        with ZipFile(path) as archive:
            need(archive.testzip() is None and len(archive.namelist()) == 20 and set(archive.namelist()) == {row['id'] + '.npy' for row in inputs['images']}, 'Raw archive member inventory differs')
            key_cases, key_misses, key_duplicates, totals = [], [], [], {stage: Counter() for stage in STAGES}
            for image in sorted(native[key]):
                trace = traces[key][image]
                data = archive.read(trace['decoded_member'])
                need(digest(data) == trace['decoded_member_sha256'], 'Raw array member differs')
                raw = np.load(io.BytesIO(data), allow_pickle=False)
                need(raw.dtype == np.float32 and raw.shape == (1, 11, 19320) and digest(raw.tobytes()) == trace['decoded_tensor_sha256'], 'Raw FP32 tensor differs')
                boxes = capture.stages.input_boxes(raw)
                need(capture.stages.prediction_records(raw, boxes, trace['native_anchor_indices']) == native[key][image], 'Saved native records do not reconstruct')
                suppressed, ties = capture.native_rank_trace(boxes, raw[0, 4], trace['native_anchor_indices'])
                need({str(index): value for index, value in suppressed.items()} == trace['native_suppression'] and ties == trace['native_equal_maximum_choices'], 'Native suppression witness replay differs')
                rows, lost, dups, graphs = analyze_image(key, image, inputs['references']['r73'][image], raw, trace, native[key][image])
                key_cases.extend(rows); key_misses.extend(lost); key_duplicates.extend(dups)
                for stage, graph in graphs.items():
                    coverage_rows.append({'checkpoint': key, 'image': image, 'stage': stage, **graph})
                    totals[stage].update({name: value for name, value in graph.items() if isinstance(value, int)})
            need(len(key_cases) == 658, 'Current reference case count differs')
            cases.extend(key_cases); misses.extend(key_misses); duplicates.extend(key_duplicates)
            prediction_count = sum(len(trace['postclip_anchor_indices']) for trace in traces[key].values())
            matched = len(key_cases) - len(key_misses)
            models[key] = {'fronts': len(key_cases), 'matched_fronts': len(key_cases) - len(key_misses), 'misses': len(key_misses),
                'final_prediction_count': prediction_count, 'extras': prediction_count - matched, 'duplicate_extras': len(key_duplicates),
                'miss_stage_counts': {stage: sum(row['stage'] == stage for row in key_misses) for stage in LOST_STAGES},
                'miss_stage_by_known_corners': {str(known): {stage: sum(row['stage'] == stage and row['known_corners'] == known for row in key_misses) for stage in LOST_STAGES} for known in (0, 1, 2)},
                'stage_coverage': {stage: dict(values) for stage, values in totals.items()}}
    return models, {'reference-cases': cases, 'misses': misses, 'duplicate-competitions': duplicates, 'stage-coverage': coverage_rows}


def run(work, source):
    if (work / (PREFIX + '-results.zip')).exists(): return verify(work, source)
    payload = prior.prepared_inputs(work)
    inputs = prior.load_inputs(payload)
    native, traces, manifest, calls, runtime = collect(work, inputs)
    gates = identity_gates(inputs, controls(ROOT), native)
    passed = all(value['passed'] for value in gates.values())
    models, details = analyze(work, inputs, native, traces, manifest) if passed else ({}, {})
    need(calls == [[key, 'original', image] for key in KEYS for image in sorted(native[key])], 'Image call order differs')
    summary = {'schema': 'current-proposals-r82-result-v1', 'status': 'completed' if passed else 'blocked_identity',
        'interpretation_allowed': passed, 'fresh_inference': True, 'training': False, 'optimizer_updates': 0, 'automatic_promotion': False,
        'development_only': True, 'primary_reference': 'r73', 'inference_calls': len(calls), 'setup_forwards': runtime['setup_forwards'],
        'model_sha256': protocol()['checkpoints'], 'models': models, 'raw_files': manifest, 'interpretation': protocol()['interpretation']}
    files = {'summary.json': encoded(summary), 'protocol.json': encoded(protocol()), 'source.json': encoded(source), 'runtime.json': encoded(runtime),
        'baseline-gates.json': encoded(gates), 'raw-manifest.json': encoded(manifest), 'calls.json': encoded(calls),
        'native-predictions.json.gz': gzip.compress(encoded(native), mtime=0), 'traces.json.gz': gzip.compress(encoded(traces), mtime=0),
        **{name + '.json.gz': gzip.compress(encoded(value), mtime=0) for name, value in details.items()},
        **{'inputs/' + name: value for name, value in payload.items()}}
    files['inventory.json'] = encoded({name: {'bytes': len(value), 'sha256': digest(value)} for name, value in files.items()})
    write_zip(work / (PREFIX + '-results.zip'), files)
    frozen(work / 'summary.json', encoded(summary))
    return verify(work, source)


def verify(work, source):
    target = work / (PREFIX + '-results.zip')
    with ZipFile(target) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        inventory = json.loads(files['inventory.json'])
        need(archive.testzip() is None and len(archive.namelist()) == len(files) and set(files) == set(inventory) | {'inventory.json'}, 'Compact ZIP membership/CRC differs')
    need(inventory == {name: {'bytes': len(value), 'sha256': digest(value)} for name, value in files.items() if name != 'inventory.json'}, 'Result inventory differs')
    need(not any(name.endswith('.npz') for name in files), 'Raw files must not be duplicated inside the compact ZIP')
    need(json.loads(files['source.json']) == source and json.loads(files['protocol.json']) == protocol(), 'Source/protocol differs')
    inputs = prior.load_inputs({name.removeprefix('inputs/'): value for name, value in files.items() if name.startswith('inputs/')})
    native = json.loads(gzip.decompress(files['native-predictions.json.gz']))
    traces = json.loads(gzip.decompress(files['traces.json.gz']))
    manifest = json.loads(files['raw-manifest.json'])
    need(set(manifest) == set(traces) == set(KEYS), 'Raw/trace checkpoint membership differs')
    gates = identity_gates(inputs, controls(ROOT), native)
    passed = all(value['passed'] for value in gates.values())
    need(json.loads(files['baseline-gates.json']) == gates, 'Identity gate replay differs')
    for key, descriptor in manifest.items():
        need(descriptor['filename'] == 'decoded-' + key + '.npz' and descriptor['arrays'] == 20 and descriptor['uncompressed_tensor_bytes'] == 20 * 11 * 19320 * 4 and descriptor['dtype'] == 'float32' and descriptor['quantization'] == 'none', 'Raw archive declaration differs')
        need(checked(work / descriptor['filename'], descriptor['sha256']).stat().st_size == descriptor['bytes'], 'Raw archive length differs')
    models, details = analyze(work, inputs, native, traces, manifest) if passed else ({}, {})
    for name, value in details.items(): need(json.loads(gzip.decompress(files[name + '.json.gz'])) == value, 'Stage/detail replay differs: ' + name)
    need(passed or not any(name in files for name in ('reference-cases.json.gz', 'misses.json.gz', 'duplicate-competitions.json.gz', 'stage-coverage.json.gz')), 'Blocked return contains stage interpretation')
    summary, runtime, calls = (json.loads(files[name + '.json']) for name in ('summary', 'runtime', 'calls'))
    need(calls == [[key, 'original', image] for key in KEYS for image in sorted(native[key])] and len(calls) == 80, 'Expected exactly 80 original-view calls')
    need(summary['status'] == ('completed' if passed else 'blocked_identity') and summary['interpretation_allowed'] == passed and summary['models'] == models
         and summary['raw_files'] == manifest and summary['inference_calls'] == 80 and summary['setup_forwards'] == 0
         and summary['model_sha256'] == protocol()['checkpoints'] and summary['training'] is False and summary['fresh_inference'] is True
         and summary['automatic_promotion'] is False and summary['optimizer_updates'] == 0, 'Result declaration or stage replay differs')
    need(runtime['device'] == 'cpu' and runtime['torch_threads'] == 4 and runtime['image_forwards'] == 80 and runtime['setup_forwards'] == 0
         and runtime['inference'] == protocol()['inference'] and runtime['inference_sources_verified'] == capture.NATIVE_SOURCES
         and all(runtime['packages'][name] == value for name, value in prior.PINNED_PACKAGES.items())
         and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False and runtime['cudnn_deterministic'] is True
         and set(runtime['fused_states']) == set(KEYS)
         and all(value['image_forwards'] == 20 and value['setup_forwards'] == 0 and value['frozen_fused_state_unchanged']
                 and value['forward_torch_threads'] == [protocol()['torch_threads']] * 20
                 for value in runtime['fused_states'].values()), 'Runtime declaration differs')
    frozen(work / 'verification.json', encoded({'status': 'passed', 'archive_sha256': sha(target), 'raw_files_sha256': {key: value['sha256'] for key, value in manifest.items()},
        'all_80_original_native_records_compared_exactly': True, 'interpretation_allowed': passed, 'fresh_inference_in_this_verification': False,
        'stage_and_suppression_replayed': passed, 'raw_fp32_files_external_not_duplicated': True}))
    print('Verified R82 compact return and four external NPZ files:', summary['status'], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'verify'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--script-sha256', required=True)
    args = parser.parse_args()
    root, work, cache = (path.resolve() for path in (args.root, args.work, args.cache_dir))
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a) for a, b in ((root, work), (root, cache), (work, cache))), 'Keep source, work and cache separate')
    source = source_identity(root, args.source_commit, args.script_sha256)
    if args.action == 'prepare':
        controls(root)
        return prior.prepare(work, cache, source)
    need(read(work / 'source.json') == source, 'Prepared source identity differs')
    return run(work, source) if args.action == 'run' else verify(work, source)


if __name__ == '__main__':
    main()
