#!/usr/bin/env python3
"""Draw every frozen R120 thin case from source pixels and retained arrays only.

No model/native-runtime imports, augmentation replay, or mutation of evidence.
The unselected dropped batch31 is shown as explicitly labeled geometry only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.abc
import importlib.metadata as metadata
import json
from pathlib import Path
import sys


class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Drawing prohibits native/model imports: ' + fullname)


sys.meta_path.insert(0, NoModels())
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

PROTOCOL_SHA = '69e6cda8f291af46ff92d450650845c2a907695a5519f5a849a67974c109cf4d'
ROLES = ('candidate', 'reference')
CONDITIONS = ('native_pose', 'single_corner_ciou')
GREEN, BLUE, ORANGE, RED = '#16a34a', '#2365bc', '#d45e00', '#b91c1c'
INK = '#17212f'
SOURCE_REL = 'docs/thesis/evidence/recording-validation-r117/thin-protocol/protocol.json'


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arrdesc(value):
    value = np.ascontiguousarray(value)
    return {'dtype': str(value.dtype), 'shape': list(value.shape),
            'sha256': hashlib.sha256(value.tobytes()).hexdigest()}


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    with path.open('xb') as stream:
        stream.write((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def dimensions(box):
    return [float(box[2] - box[0]), float(box[3] - box[1])]


def dimension_text(box):
    w, h = dimensions(box)
    return f'{w:.2f} x {h:.2f} px'


def identity(row):
    return f"{row['image']} | line {row['source_line_one_based']} (row {row['source_row_zero_based']}, zero-based)"


def scalar(value, places=3):
    return 'undefined' if value is None else f'{value:.{places}f}'


def plain_iou(boxes, target):
    boxes, target = np.asarray(boxes, dtype=float), np.asarray(target, dtype=float)
    inter = np.maximum(np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2]), 0).prod(1)
    union = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1) + np.maximum(target[2:] - target[:2], 0).prod() - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def packed_boxes(batch, bi):
    values = batch['bboxes'][batch['batch_idx'].astype(int) == bi]
    wh = np.asarray([batch['img'].shape[3], batch['img'].shape[2]] * 2, np.float32)
    values = values * wh
    return np.concatenate((values[:, :2] - values[:, 2:] / np.float32(2),
                           values[:, :2] + values[:, 2:] / np.float32(2)), axis=1)


def affine_boxes(values, observation, width, height):
    # Same independent source-space arithmetic audited in R117: no pre-affine
    # LetterBox; original 1280x720 images already have longest side 1280.
    need((width, height) == (1280, 720), 'Frozen thin-source dimension contract differs')
    center, half = values[:, 1:3], values[:, 3:5] / np.float32(2)
    boxes = np.concatenate((center - half, center + half), axis=1)
    boxes *= np.asarray([width, height, width, height], np.float32)
    points = np.ones((4 * len(values), 3), np.float32)
    points[:, :2] = boxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(-1, 2)
    transformed = (points @ np.asarray(observation['affine_matrix'], np.float32).T)[:, :2].reshape(-1, 4, 2)
    before = np.concatenate((transformed.min(1), transformed.max(1)), 1)
    clipped = before.copy()
    w, h = observation['output_size']
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, w)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, h)
    return boxes, before, clipped


def reflected(boxes, width):
    result = boxes.copy()
    result[:, 0] = width - boxes[:, 2]
    result[:, 2] = width - boxes[:, 0]
    return result


def crop_window(boxes, width, height, min_width=120, min_height=86, padding=22, outside_top=False):
    values = np.asarray(boxes, dtype=float).reshape(-1, 4)
    left, top = values[:, :2].min(0)
    right, bottom = values[:, 2:].max(0)
    center = np.asarray([(left + right) / 2, (top + bottom) / 2])
    size = np.maximum([right - left + 2 * padding, bottom - top + 2 * padding], [min_width, min_height])
    x0, y0 = center - size / 2
    x1, y1 = center + size / 2
    if outside_top:
        y0, y1 = min(y0, -24), max(y1, 45)
    else:
        y0, y1 = max(0, y0), min(height, y1)
    return [max(0, int(np.floor(x0))), int(np.floor(y0)), min(width, int(np.ceil(x1))), int(np.ceil(y1))]


def image_panel(ax, pixels, window, geometry_only=False):
    x0, y0, x1, y1 = window
    ax.set_facecolor('#eef0f3')
    if pixels is not None:
        h, w = pixels.shape[:2]
        ix0, iy0, ix1, iy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        need(ix1 > ix0 and iy1 > iy0, 'Display crop misses all archived pixels')
        ax.imshow(pixels[iy0:iy1, ix0:ix1], extent=(ix0, ix1, iy1, iy0),
                  origin='upper', interpolation='nearest')
    elif geometry_only:
        # Anchor the annotation in data coordinates wholly below y=0. A
        # centered axes-relative box can overlap the zero-height clipping line.
        ax.text((x0 + x1) / 2, 7, 'GEOMETRY ONLY\nFinal pixels not archived\nBatch 31: no detector call',
                transform=ax.transData, ha='center', va='top', fontsize=7.5, color=INK,
                bbox={'facecolor': 'white', 'edgecolor': '#c5cad1', 'pad': 3})
    if y0 < 0:
        ax.axhspan(y0, 0, facecolor='#e7e9ed', hatch='///', edgecolor='#c8ccd3', linewidth=0)
        ax.axhline(0, color=INK, linewidth=1)
        ax.text(.02, .96, 'Outside image: no pixels', transform=ax.transAxes, va='top', fontsize=8,
                color=INK, bbox={'facecolor': '#f5f6f8', 'edgecolor': 'none', 'alpha': .94, 'pad': 2})
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=7, length=2)
    ax.set_xlabel('x (pixels)', fontsize=8, labelpad=1)
    ax.set_ylabel('y (pixels)', fontsize=8, labelpad=1)
    for spine in ax.spines.values():
        spine.set_edgecolor('#a9b1bb')


def draw_box(ax, box, color, style='-', width=1.7):
    box = np.asarray(box, dtype=float)
    effects = [pe.Stroke(linewidth=width + 1, foreground='white', alpha=.8), pe.Normal()]
    if box[3] == box[1] or box[2] == box[0]:
        line, = ax.plot([box[0], box[2]], [box[1], box[3]], color=color, linewidth=width,
                        linestyle=style, zorder=8)
        line.set_path_effects(effects)
    else:
        patch = Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False,
                          edgecolor=color, linewidth=width, linestyle=style, zorder=7)
        patch.set_path_effects(effects)
        ax.add_patch(patch)


def draw_known(ax, points):
    for index, point in enumerate(points):
        if point[2] > 0:
            ax.scatter(point[0], point[1], s=27, c=GREEN, marker='o', edgecolors='white', linewidths=.9, zorder=11)
            ax.annotate(f'K{index}', point[:2], xytext=(4, 5), textcoords='offset points', fontsize=7,
                        color=INK, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85, 'pad': 1})


def legend(fig, assignment=False):
    items = [Line2D([0], [0], color=GREEN, lw=2, label='GT box / known GT corner')]
    if assignment:
        items += [Line2D([0], [0], color=BLUE, lw=2, label='Native selected box'),
                  Line2D([0], [0], color=ORANGE, lw=2, ls='--', label='CIoU-only selected box'),
                  Line2D([0], [0], color=INK, marker='x', ls='', label='Selected anchor center')]
    else:
        items += [Line2D([0], [0], color=RED, lw=2, ls='--', label='Dropped affine box'),
                  Line2D([0], [0], color=RED, lw=2, label='Zero-height clipped box')]
    fig.legend(handles=items, loc='lower center', ncol=len(items), frameon=False, fontsize=9, bbox_to_anchor=(.5, .012))


def source_panels(axes, item):
    row = item['mapping']
    original_box = np.asarray(row['source_bbox_xyxy'])
    image_panel(axes[0], item['original'], crop_window([original_box], item['original'].shape[1], item['original'].shape[0]))
    draw_box(axes[0], original_box, GREEN)
    draw_known(axes[0], item['source_points'])
    axes[0].set_title(identity(row) + '\nOriginal GT: ' + dimension_text(original_box), fontsize=9, color=INK, loc='left')
    if row['survives_native_affine']:
        box = item['final_box']
        image_panel(axes[1], item['augmented'], crop_window([box], item['augmented'].shape[1], item['augmented'].shape[0]))
        draw_box(axes[1], box, GREEN)
        draw_known(axes[1], item['final_points'])
        subtitle = f"Retained | batch {row['traced_pass_batch_index']}, image {row['traced_pass_image_index']}, target row {row['retained_target_row_zero_based']}\nSaved final pixels; GT {dimension_text(box)}"
    else:
        before, clipped = item['display_before'], item['display_clipped']
        w, h = item['output_size']
        image_panel(axes[1], item['augmented'], crop_window([before, clipped], w, h, min_width=210, min_height=140, outside_top=True),
                    geometry_only=item['augmented'] is None)
        draw_box(axes[1], before, RED, '--')
        draw_box(axes[1], clipped, RED, '-', 2.4)
        axes[1].annotate('Clipped height = 0', ((clipped[0] + clipped[2]) / 2, 0), xytext=(0, 11),
                         textcoords='offset points', fontsize=8, color=RED, ha='center',
                         bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .9, 'pad': 1})
        subtitle = 'Dropped: affine box entirely above y = 0\n' + (
            'Saved batch29 pixels; horizontal flip state verified' if item['augmented'] is not None
            else 'Audited pre-flip geometry; final pixels unavailable')
    axes[1].set_title(subtitle, fontsize=9, color=INK, loc='left')


def assignment_panel(ax, item, role_case, conditions, window):
    image_panel(ax, item['augmented'], window)
    draw_box(ax, role_case['gt_box_xyxy'], GREEN, width=2.0)
    draw_known(ax, role_case['gt_keypoints'])
    for condition in conditions:
        color = BLUE if condition == 'native_pose' else ORANGE
        style = '-' if condition == 'native_pose' else '--'
        for positive in role_case['conditions'][condition]['positives']:
            draw_box(ax, positive['box_xyxy'], color, style, 1.5)
            ax.scatter(*positive['anchor_center_xy'], c=color, marker='x', s=30, linewidths=1.2, zorder=12)


def classification(row):
    delta = row['assigned_iou_change']
    if delta is None:
        a, b = row['native_pose']['positive_count'], row['single_corner_ciou']['positive_count']
        return 'gained assignment' if b > a else ('lost assignment' if b < a else 'unassigned in both')
    if delta == 0:
        return 'assigned IoU unchanged'
    return f"assigned IoU {'higher' if delta > 0 else 'lower'} ({delta:+.4f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['repo', 'input-root', 'batches', 'dataset', 'result-root', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    need(not args.output.exists() or not any(args.output.iterdir()), 'Existing drawing artifacts preserved')
    args.output.mkdir(parents=True, exist_ok=True)
    tracked = {}
    def bind(path, expected=None):
        path = path.resolve()
        digest = sha(path)
        need(expected is None or digest == expected, 'Drawing source hash differs: ' + str(path))
        tracked[str(path)] = {'bytes': path.stat().st_size, 'sha256': digest}
        return path

    design = read(bind(args.repo / SOURCE_REL, PROTOCOL_SHA))
    materialization = read(bind(args.input_root / 'materialization.json'))
    need(materialization['status'] == 'passed', 'Input materialization is not passed')
    for name, descriptor in materialization['files'].items():
        bind(args.input_root / name, descriptor['sha256'])
    sources = read(args.input_root / 'input-validation.json')
    maps = read(args.input_root / 'source-to-retained.json')['rows']
    need(len(maps) == 10 and sum(r['survives_native_affine'] for r in maps) == 8, 'Source disposition coverage differs')
    receipt = read(bind(args.result_root / 'receipt.json'))
    # The producer receipt is the pre-drawing reference. Verify its complete
    # inventory now and again after rendering, including files not plotted.
    for name, descriptor in receipt['files'].items():
        path = bind(args.result_root / name, descriptor['sha256'])
        need(path.stat().st_size == descriptor['bytes'], 'Producer receipt file size differs: ' + name)
    for name in ['results.json', 'summary.json', 'array-manifest.json', 'execution.json']:
        bind(args.result_root / name, receipt['files'][name]['sha256'])
    need(read(args.result_root / 'execution.json')['status'] == 'complete', 'R120 execution is not complete')
    cases = read(args.result_root / 'results.json')['results']
    bundles = {(r['role'], r['batch_index']): r for r in read(args.result_root / 'array-manifest.json')['cases']}
    selected = {r['batch_index']: r for r in materialization['selected_batches']}
    source_lookup = {r['id']: r for r in sources['source_images_and_labels']}
    observations = {r['image']: r for r in sources['augmentation_audit']}
    batch_cache, original_cache, label_cache = {}, {}, {}
    def batch(index):
        if index not in batch_cache:
            specification = selected[index]
            path = bind(args.batches / specification['file'], specification['file_sha256'])
            with np.load(path, allow_pickle=False) as archive:
                value = {k: archive[k].copy() for k in archive.files}
            need({k: arrdesc(v) for k, v in value.items()} == specification['arrays'], 'Saved tensor descriptors differ')
            batch_cache[index] = value
        return batch_cache[index]

    display, disposition_rows = {}, []
    for row in maps:
        image = row['image']
        if image not in original_cache:
            original_path = bind(args.dataset / source_lookup[image]['image'], source_lookup[image]['image_sha256'])
            label_path = bind(args.dataset / source_lookup[image]['label'], source_lookup[image]['label_sha256'])
            with Image.open(original_path) as opened:
                original_cache[image] = np.asarray(opened.convert('RGB')).copy()
            label_cache[image] = np.asarray([list(map(float, line.split())) for line in label_path.read_text().splitlines()], np.float32).reshape(-1, 11)
        original, values = original_cache[image], label_cache[image]
        h, w = original.shape[:2]
        i = row['source_row_zero_based']
        source_points = values[i, 5:].reshape(2, 3).copy()
        source_points[:, :2] *= np.asarray([w, h], np.float32)
        obs = observations[image]
        original_boxes, before, clipped = affine_boxes(values, obs, w, h)
        need(np.array_equal(original_boxes[i], np.asarray(row['source_bbox_xyxy'], np.float32)), 'Source GT plotting coordinates differ')
        need(np.array_equal(before[i], np.asarray(row['reconstructed_bbox_before_clipping'], np.float32)) and
             np.array_equal(clipped[i], np.asarray(row['reconstructed_bbox_after_clipping'], np.float32)), 'Audited clipping coordinates differ')
        item = {'mapping': row, 'original': original, 'source_points': source_points, 'output_size': obs['output_size'],
                'augmented': None, 'display_before': before[i], 'display_clipped': clipped[i],
                'horizontal_flip_inferred': None, 'horizontal_flip_max_abs_error_px': None}
        index, bi = row['traced_pass_batch_index'], row['traced_pass_image_index']
        if index in selected:
            arrays = batch(index)
            item['augmented'] = arrays['img'][bi].transpose(1, 2, 0)
            keep = obs['retained_source_rows_zero_based']
            packed = packed_boxes(arrays, bi)
            candidates = (clipped[keep], reflected(clipped[keep], obs['output_size'][0]))
            errors = [float(np.max(np.abs(packed - candidate))) for candidate in candidates]
            flip = int(np.argmin(errors))
            need(errors[flip] < .001 and errors[1 - flip] > 1, 'Could not uniquely infer flip from archived GT coordinates')
            item['horizontal_flip_inferred'] = bool(flip)
            item['horizontal_flip_max_abs_error_px'] = errors[flip]
            if flip:
                item['display_before'] = reflected(before[[i]], obs['output_size'][0])[0]
                item['display_clipped'] = reflected(clipped[[i]], obs['output_size'][0])[0]
            if row['survives_native_affine']:
                item['final_box'] = packed[row['retained_target_row_zero_based']]
                points = arrays['keypoints'][row['batch_target_row_zero_based']].copy()
                points[:, :2] *= np.asarray(obs['output_size'], np.float32)
                item['final_points'] = points
        else:
            need(index == 31 and image == 'new_000024' and not row['survives_native_affine'], 'Unexpected missing final pixels')
        display[row['source_id']] = item
        disposition_rows.append({**row, 'source_dimensions_px': dimensions(row['source_bbox_xyxy']),
                                 'final_tensor_pixels_available': item['augmented'] is not None,
                                 'final_target_bbox_xyxy': item['final_box'].tolist() if 'final_box' in item else None,
                                 'display_before_clipping_xyxy': item['display_before'].tolist(),
                                 'display_after_clipping_xyxy': item['display_clipped'].tolist(),
                                 'horizontal_flip_inferred_from_all_retained_boxes': item['horizontal_flip_inferred'],
                                 'horizontal_flip_max_abs_error_px': item['horizontal_flip_max_abs_error_px'],
                                 'missing_pixels_explanation': None if item['augmented'] is not None else
                                 'Batch31 was not selected for detector execution; final augmented pixels were not archived. Panel shows independently audited pre-flip geometry only.'})

    drawn_cases = {r['source_id']: {} for r in maps if r['survives_native_affine']}
    for case in cases:
        role, index = case['role'], case['batch_index']
        need(role in ROLES and index in selected, 'Unexpected result case')
        relevant = [r for r in case['targets'] if r['is_prescribed_thin_source']]
        bundle = bundles[(role, index)]
        native_path = bind(args.result_root / bundle['native_file'], bundle['native_file_sha256'])
        delta_path = bind(args.result_root / bundle['alternative_delta_file'], bundle['alternative_delta_file_sha256'])
        with np.load(native_path, allow_pickle=False) as native, np.load(delta_path, allow_pickle=False) as delta:
            cache = {}
            def array(condition, key):
                fullkey = 'one2one/' + key
                pair = (condition, fullkey)
                if pair not in cache:
                    chosen = delta if condition == 'single_corner_ciou' and fullkey in delta.files else native
                    value = chosen[fullkey].copy()
                    need(arrdesc(value) == bundle['conditions'][condition][fullkey], 'Drawing array descriptor differs')
                    cache[pair] = value
                return cache[pair]
            for row in relevant:
                sid, bi, gi = row['thin_source_id'], row['batch_image_index'], row['retained_target_row_zero_based']
                need(role not in drawn_cases[sid], 'Repeated thin source result')
                gt = array('native_pose', 'input_4')[bi, gi]
                points = array('native_pose', 'input_gt_kpts')[bi, gi]
                boxes = array('native_pose', 'input_1')[bi]
                need(np.array_equal(gt, display[sid]['final_box']) and np.array_equal(points, display[sid]['final_points']),
                     'Image tensor and captured GT geometry differ')
                need(gt.tolist() == row['post_augmentation_bbox_xyxy'], 'Caption GT box differs')
                overlap = plain_iou(boxes, gt)
                eligible = array('native_pose', 'eligible')[bi, gi].astype(bool)
                need(float(overlap.max()) == row['max_raw_iou'] and int(eligible.sum()) == row['native_center_eligible_count'],
                     'Raw/eligible caption differs')
                need((float(overlap[eligible].max()) if eligible.any() else None) == row['max_center_eligible_iou'],
                     'Eligible maximum caption differs')
                conditions = {}
                for condition in CONDITIONS:
                    owners, foreground = array(condition, 'owner')[bi], array(condition, 'fg')[bi].astype(bool)
                    anchors = np.flatnonzero(foreground & (owners == gi)).tolist()
                    need(anchors == [p['anchor'] for p in row[condition]['positives']], 'Selected anchors differ from saved arrays')
                    positives = []
                    for positive in row[condition]['positives']:
                        anchor = positive['anchor']
                        box = array(condition, 'input_1')[bi, anchor]
                        center = array(condition, 'input_2')[anchor]
                        need(float(plain_iou(np.asarray([box]), gt)[0]) == positive['box_iou'] and
                             float(array(condition, 'input_0')[bi, anchor, 0]) == positive['p'] and
                             float(array(condition, 'q')[bi, anchor, 0]) == positive['q'], 'Selected-box caption differs')
                        positives.append({**positive, 'box_xyxy': box.tolist(), 'anchor_center_xy': center.tolist()})
                    conditions[condition] = {**row[condition], 'positives': positives}
                drawn_cases[sid][role] = {'row': row, 'gt_box_xyxy': gt.tolist(), 'gt_keypoints': points.tolist(),
                                          'conditions': conditions, 'observed_change': classification(row)}
    need(len(drawn_cases) == 8 and all(set(v) == set(ROLES) for v in drawn_cases.values()), 'All eight cases/roles not represented')
    for sid, roles in drawn_cases.items():
        boxes = [roles['candidate']['gt_box_xyxy']]
        boxes.extend(p['box_xyxy'] for role in ROLES for condition in CONDITIONS for p in roles[role]['conditions'][condition]['positives'])
        item = display[sid]
        item['assignment_window'] = crop_window(boxes, item['augmented'].shape[1], item['augmented'].shape[0], min_width=120, min_height=100)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.titleweight': 'regular', 'figure.facecolor': 'white'})
    artifact_rows = []
    def export(fig, filename, covered, kind, pdf):
        path = args.output / filename
        need(not path.exists(), 'Existing figure preserved')
        fig.savefig(path, dpi=155, facecolor='white')
        pdf.savefig(fig, facecolor='white')
        artifact_rows.append({'file': filename, 'bytes': path.stat().st_size, 'sha256': sha(path),
                              'kind': kind, 'covered_source_ids': covered})
        plt.close(fig)

    pdf_path = args.output / 'thin-training-r120-diagnostics.pdf'
    with PdfPages(pdf_path, metadata={'Title': 'R120 complete thin-source diagnostics',
                                     'Author': 'Siuuuers/dl', 'Subject': 'Frozen TRAIN assignment screen; no updated detection claim'}) as pdf:
        for page in range(2):
            page_rows = maps[page * 5:(page + 1) * 5]
            fig, axes = plt.subplots(5, 2, figsize=(14, 15.2))
            for pair, row in zip(axes, page_rows):
                source_panels(pair, display[row['source_id']])
            fig.suptitle(f'Thin-source dispositions | {page + 1}/2\nOriginal source pixels and the frozen augmentation realization', fontsize=15, y=.985)
            fig.text(.5, .048, 'All 10 sources are included. Two fully clipped sources remain dropped; neither is a model false negative.', ha='center', fontsize=10)
            legend(fig)
            fig.subplots_adjust(top=.925, bottom=.09, hspace=.70, wspace=.20)
            export(fig, f'source-dispositions-{page + 1}.png', [r['source_id'] for r in page_rows], 'source_dispositions', pdf)

        retained = [r for r in maps if r['survives_native_affine']]
        fig, axes = plt.subplots(8, 2, figsize=(14, 22))
        for pair, row in zip(axes, retained):
            sid, item = row['source_id'], display[row['source_id']]
            for ax, role in zip(pair, ROLES):
                case = drawn_cases[sid][role]
                assignment_panel(ax, item, case, CONDITIONS, item['assignment_window'])
                a, b = case['conditions']['native_pose'], case['conditions']['single_corner_ciou']
                native_p = a['positives'][0]['p'] if a['positives'] else None
                alt_p = b['positives'][0]['p'] if b['positives'] else None
                raw = case['row']
                ax.set_title(f"{role.title()} | {identity(row)}\nIoU {scalar(a['assigned_iou'])} -> {scalar(b['assigned_iou'])}; p {scalar(native_p)} -> {scalar(alt_p)}\nMax raw / eligible {scalar(raw['max_raw_iou'])} / {scalar(raw['max_center_eligible_iou'])}; {case['observed_change']}",
                             fontsize=8.6, color=INK, loc='left')
        fig.suptitle('All eight retained thin sources | Candidate and reference\nNative and CIoU-only selections on identical, unupdated TRAIN predictions', fontsize=15, y=.99)
        fig.text(.5, .041, 'Identical crop windows within each source. Higher assigned IoU does not demonstrate recovery of a final detection.', ha='center', fontsize=10)
        legend(fig, assignment=True)
        fig.subplots_adjust(top=.915, bottom=.07, hspace=.78, wspace=.20)
        export(fig, 'all-eight-assignment-overview.png', [r['source_id'] for r in retained], 'all_assignment_overview', pdf)

        for row in retained:
            sid, item = row['source_id'], display[row['source_id']]
            fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
            for pair, role in zip(axes, ROLES):
                case = drawn_cases[sid][role]
                for ax, condition in zip(pair, CONDITIONS):
                    value = case['conditions'][condition]
                    assignment_panel(ax, item, case, [condition], item['assignment_window'])
                    label = 'Native pose quality' if condition == 'native_pose' else 'CIoU-only, one-known one2one'
                    if value['positives']:
                        pos = value['positives'][0]
                        detail = f"Anchor {pos['anchor']} | IoU {pos['box_iou']:.4f} | p {pos['p']:.5f} | q {pos['q']:.5f}"
                    else:
                        detail = 'No assigned positive; assigned IoU is undefined'
                    ax.set_title(f'{role.title()} | {label}\n{detail}', fontsize=10, color=INK, loc='left')
            final = item['final_box']
            fig.suptitle(identity(row) + f"\nSource GT {dimension_text(row['source_bbox_xyxy'])} -> final GT {dimension_text(final)}", fontsize=14, y=.98)
            texts = []
            for role in ROLES:
                value = drawn_cases[sid][role]
                raw = value['row']
                texts.append(f"{role.title()}: max raw IoU {scalar(raw['max_raw_iou'])}; max eligible IoU {scalar(raw['max_center_eligible_iou'])}; eligible anchors {raw['native_center_eligible_count']}; {value['observed_change']}")
            fig.text(.5, .10, '\n'.join(texts), ha='center', fontsize=9)
            fig.text(.5, .059, 'Saved FP32 TRAIN pixels; no weights updated. Known GT corners only. Display confidence is diagnostic, not calibrated detection performance.', ha='center', fontsize=9)
            legend(fig, assignment=True)
            fig.subplots_adjust(top=.86, bottom=.18, hspace=.55, wspace=.20)
            filename = f"case-{row['image']}-line{row['source_line_one_based']:02d}.png"
            export(fig, filename, [sid], 'individual_assignment', pdf)

    artifact_rows.append({'file': pdf_path.name, 'bytes': pdf_path.stat().st_size, 'sha256': sha(pdf_path),
                          'kind': 'complete_figure_pdf', 'covered_source_ids': [r['source_id'] for r in maps]})
    save(args.output / 'plot-data.json', {'schema': 'r120-complete-diagnostic-drawing-data-v1',
         'source_dispositions': disposition_rows, 'assignments': drawn_cases,
         'drawing_contract': {'source_and_tensor_pixels_used_directly': True,
              'pixel_interpolation': 'nearest; no enhancement or reconstructed pixel content',
              'coordinates': 'Absolute source/image pixel edge coordinates; y increases downward.',
              'cropping': 'All four assignment panels for one source use the same window, covering GT and every selected box.',
              'unknown_keypoints_drawn': False, 'new_000024_augmented_panel': 'Geometry only; unavailable final pixels are explicitly labeled.',
              'horizontal_flip_for_dropped_new_000066': 'Inferred from all retained target boxes and checked to <0.001px against saved final boxes.',
              'no_result_selection': 'All 10 source dispositions, all eight retained sources, both checkpoint roles, both conditions.'},
         'figures': artifact_rows})
    navigation = [
        '# R120 complete thin-source diagnostic figures', '',
        'These figures include all ten frozen source dispositions and all eight retained thin targets for both checkpoints and both assignment conditions. They show the same unupdated TRAIN predictions used by the diagnostic; no recognition improvement is measured.', '',
        '## Complete views', '',
        '- [All figures in one PDF](thin-training-r120-diagnostics.pdf)',
        '- [Source dispositions 1–5](source-dispositions-1.png)',
        '- [Source dispositions 6–10](source-dispositions-2.png)',
        '- [All eight candidate/reference assignment comparisons](all-eight-assignment-overview.png)', '',
        '## Assigned-IoU comparison and individual figures', '',
        '| Source | Candidate native → CIoU-only | Reference native → CIoU-only | Figure |',
        '|---|---:|---:|---|']
    for row in retained:
        sid = row['source_id']
        values = []
        for role in ROLES:
            case = drawn_cases[sid][role]['conditions']
            values.append(scalar(case['native_pose']['assigned_iou'], 4) + ' → ' + scalar(case['single_corner_ciou']['assigned_iou'], 4))
        filename = f"case-{row['image']}-line{row['source_line_one_based']:02d}.png"
        navigation.append(f"| {sid} | {values[0]} | {values[1]} | [Four-panel comparison]({filename}) |")
    navigation += ['', '## Drawing contract', '',
        'Original RGB images and saved normalized FP32 image tensors supply the pixels directly. Nearest-neighbor display interpolation preserves the appearance of the archived pixels. Crop windows use absolute pixel coordinates, with y increasing downward. Each retained source uses the same crop window across candidate/reference and native/alternative panels.', '',
        'Green marks the GT box and known GT keypoints. Blue marks the native selected box; orange marks the CIoU-only selected box. Crosses mark selected anchor centers. Unknown keypoints are omitted. Selected boxes, anchors, scores, target qualities and IoUs are checked against hash-bound saved arrays before drawing. Unchanged, favorable and adverse cases are all included.', '',
        'The dropped new_000024/train-line1 source belongs to unselected batch31. Its final augmented pixels were not archived, so its right-hand panel is explicitly geometry-only: the saved affine box lies entirely above y=0 and clips to zero height. It is not a reconstructed photograph. The dropped new_000066/train-line19 source uses actual archived batch29 pixels; its flip state is inferred from all retained GT boxes and checked against saved final coordinates. Neither dropped source is counted as a model false negative.', '',
        'Displayed source lines are one-based; explicitly labeled row indices are zero-based. Geometric extents, full selected-box coordinates, raw/eligible maximum IoUs, flip checks, figure hashes and input bindings are available in [plot-data.json](plot-data.json) and [drawing-receipt.json](drawing-receipt.json).', '']
    (args.output / 'README.md').write_text('\n'.join(navigation))
    for path, descriptor in tracked.items():
        need(sha(path) == descriptor['sha256'] and Path(path).stat().st_size == descriptor['bytes'],
             'Drawing modified an input: ' + path)
    all_artifacts = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(args.output.iterdir()) if p.is_file()}
    save(args.output / 'drawing-receipt.json', {'schema': 'r120-diagnostic-drawing-receipt-v1', 'status': 'passed',
         'script_sha256': sha(__file__), 'r117_protocol_sha256': PROTOCOL_SHA,
         'source_files_verified_before_and_after': tracked, 'artifacts': all_artifacts,
         'complete_producer_receipt_file_inventory_verified_before_and_after': True,
         'producer_receipt_files_verified': len(receipt['files']),
         'source_dispositions': 10, 'retained_sources': 8, 'dropped_sources': 2,
         'checkpoint_roles': 2, 'assignment_conditions': 2, 'drawn_assignment_contrasts': 32,
         'original_source_images': 9, 'augmented_source_images_with_saved_pixels': 8,
         'geometry_only_dropped_source_images': 1, 'png_figures': 11, 'complete_pdf_pages': 11,
         'packages': {name: metadata.version(name) for name in ['numpy', 'pillow', 'matplotlib']},
         'model_imports': 0, 'model_loads': 0, 'model_forwards': 0, 'native_augmentation_replays': 0,
         'input_or_raw_receipt_modifications': 0, 'promotion': False})
    print(json.dumps({'status': 'passed', 'figures': 11, 'source_dispositions': 10, 'retained_sources': 8,
                      'drawing_receipt_sha256': sha(args.output / 'drawing-receipt.json')}, indent=2))


if __name__ == '__main__':
    main()
