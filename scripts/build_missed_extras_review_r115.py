#!/usr/bin/env python3
"""Build a five-page original-pixel review of the frozen R113 candidate errors.

Requires Python, NumPy, Pillow and ReportLab. No model code is imported or run.
All evidence and original image files are verified before PDF construction.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

PDF_NAME = 'missed-extras-cropped-review-r115.pdf'
RETURN_COMMIT = 'b8afadf45667d936866471ad812a8bdc502f7b69'
AUDIT_COMMIT = 'e28411474bb8acf33afa50708c33c40fc0e3fbe9'
SOURCE_COMMIT = 'c9390e0f4f03ec1fce69006091f5bdade5ac085f'
PINNED_RETURN = {
    'evaluation/summary.json': 'e3934b7f7e6481d4222032754fa1b49ffcf1c6b29ca88ce5f58e0c5508743476',
    'evaluation/details.json.gz': '98534eff3b5939019ac4731b045321ea68f8b4eae4f9bfff650076917ac84f0a',
    'evaluation/native-stage-arrays.npz': '4a29fb16fabdf33aac58dcd81368863da7055b6f42a81158407fed5b7517daeb',
}
PINNED_ANALYSIS = {
    'summary.json': '4b4284c64a622701d8c92baed562baf60d9736c920a64f7839df2704f9ea3a78',
    'actual-extras.json': '293139edd74d56ead2f1b46f7ea84829e95fe898f6d2b66dee02bf6a3a69bf1b',
    'all-reference-stages.json.gz': '8a48f7b77825dede9a755ef21228739328ba7f95f8c24107674e0ef6381aa4d4',
}
YELLOW = colors.HexColor('#FFD43B')
MAGENTA = colors.HexColor('#D719A4')
CYAN = colors.HexColor('#00AFC4')
INK = colors.HexColor('#17202B')
MUTED = colors.HexColor('#52616C')
RULE = colors.HexColor('#CFD8DF')
FONT_FILES = {name: Path(reportlab.__file__).resolve().parent/'fonts'/filename
              for name, filename in (('ReviewSans', 'Vera.ttf'), ('ReviewSans-Bold', 'VeraBd.ttf'))}
for font_name, font_path in FONT_FILES.items():
    pdfmetrics.registerFont(TTFont(font_name, str(font_path)))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    raw = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    return json.loads(raw)


def iou(a, b):
    shared = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - shared
    return shared / union if shared else 0.


def accepted(point):
    return all(math.isfinite(x) for x in point) and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5


def mapped(dense, anchor):
    values = dense[0, :, anchor].copy()
    values[[1, 3, 6, 9]] -= np.float32(8)
    values[[0, 2, 5, 8]] = np.clip(values[[0, 2, 5, 8]], 0, 1280)
    values[[1, 3, 6, 9]] = np.clip(values[[1, 3, 6, 9]], 0, 720)
    row = values.tolist()
    return {'class_id': 0, 'bbox_xyxy': row[:4], 'confidence': row[4], 'keypoints': [row[5:8], row[8:11]]}


def read_gold(path):
    result = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = list(map(float, line.split()))
        assert len(row) == 11 and row[0] == 0 and row[7] in (0, 2) and row[10] in (0, 2)
        _, x, y, w, h, lx, ly, lv, rx, ry, rv = row
        result.append({'bbox_xyxy': [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
                       'keypoints': [[lx*1280, ly*720, int(lv)], [rx*1280, ry*720, int(rv)]]})
    return result


def crop_for(case, aspect):
    boxes, points = [], []
    if case['reference'] is not None:
        boxes.append(case['reference']['bbox_xyxy'])
        points.extend(p for p in case['reference']['keypoints'] if p[2] == 2)
    for key in ('dense_proposal', 'final_output'):
        if case.get(key):
            prediction = case[key]['prediction']
            boxes.append(prediction['bbox_xyxy'])
            points.extend(p for p in prediction['keypoints'] if accepted(p))
    assert boxes
    x0 = min([b[0] for b in boxes] + [p[0] for p in points])
    y0 = min([b[1] for b in boxes] + [p[1] for p in points])
    x1 = max([b[2] for b in boxes] + [p[0] for p in points])
    y1 = max([b[3] for b in boxes] + [p[1] for p in points])
    pad = max(10., min(20., .08 * max(x1-x0, y1-y0)))
    width, height = max(100., x1-x0+2*pad), max(52., y1-y0+2*pad)
    width, height = max(width, height*aspect), max(height, width/aspect)
    width, height = min(1280., width), min(720., height)
    left = min(max(0., (x0+x1-width)/2), 1280-width)
    top = min(max(0., (y0+y1-height)/2), 720-height)
    return [math.floor(left), math.floor(top), min(1280, math.ceil(left+width)), min(720, math.ceil(top+height))]


def draw_text(c, x, y, text, size=8.1, bold=False, color=INK, maximum=None):
    font = 'ReviewSans-Bold' if bold else 'ReviewSans'
    if maximum is not None:
        assert stringWidth(text, font, size) <= maximum, (text, stringWidth(text, font, size), maximum)
    c.setFillColor(color)
    c.setFont(font, size)
    c.drawString(x, y, text)


def marker(c, x, y, color, reference):
    c.setFillColor(color)
    c.setStrokeColor(colors.black)
    c.setLineWidth(.45)
    if reference:
        p = c.beginPath()
        p.moveTo(x, y+2.6)
        p.lineTo(x+2.6, y)
        p.lineTo(x, y-2.6)
        p.lineTo(x-2.6, y)
        p.close()
        c.drawPath(p, stroke=1, fill=1)
    else:
        c.circle(x, y, 2.2, stroke=1, fill=1)


def draw_panel(c, image, crop, x, y, width, height, overlays):
    region = image.crop(tuple(crop))
    scale = min(width/region.width, height/region.height)
    w, h = region.width*scale, region.height*scale
    px, py = x+(width-w)/2, y+(height-h)/2
    c.setFillColor(colors.HexColor('#F2F5F7'))
    c.rect(x, y, width, height, stroke=0, fill=1)
    c.saveState()
    path = c.beginPath()
    path.rect(px, py, w, h)
    c.clipPath(path, stroke=0, fill=0)
    c.drawImage(ImageReader(region), px, py, w, h)
    def transform(u, v):
        return px+(u-crop[0])*scale, py+h-(v-crop[1])*scale
    for record, color, reference, dashed in overlays:
        bx0, by0 = transform(record['bbox_xyxy'][0], record['bbox_xyxy'][1])
        bx1, by1 = transform(record['bbox_xyxy'][2], record['bbox_xyxy'][3])
        c.setDash([3.2, 2.1] if dashed else [])
        c.setStrokeColor(colors.HexColor('#14202A'))
        c.setLineWidth(1.65)
        c.rect(bx0, by1, bx1-bx0, by0-by1, stroke=1, fill=0)
        c.setStrokeColor(color)
        c.setLineWidth(1.05)
        c.rect(bx0, by1, bx1-bx0, by0-by1, stroke=1, fill=0)
        c.setDash([])
        for point in record['keypoints']:
            if (point[2] == 2 if reference else accepted(point)):
                marker(c, *transform(point[0], point[1]), color, reference)
    c.restoreState()
    c.setStrokeColor(RULE)
    c.setLineWidth(.35)
    c.rect(x, y, width, height, stroke=1, fill=0)


def header(c, page, section):
    w, h = A4
    draw_text(c, 26, h-28, 'Misses and extras - cropped review', 16, True)
    draw_text(c, w-116, h-27, 'R115 | 03 Dec 2026', 8.1, color=MUTED)
    draw_text(c, 26, h-47, 'Candidate one-to-one: 10 misses | 0 duplicate extras | 15 other extras', 10.1, True)
    draw_text(c, 26, h-61, '20 images / 666 fronts | score >0.25 | match IoU >=0.50 | shown predicted corners >=0.50.', 8.2)
    draw_text(c, 26, h-74, 'Corner tradeoff: pairs <=5 px 567 to 570/583; common-slot median 1.597 to 1.805 px.', 8.4, color=MUTED)
    for x, color, dashed, text, ref in (
        (26, YELLOW, False, 'R111 label / known corners', True),
        (206, MAGENTA, False, 'Final output / accepted corners', False),
        (399, CYAN, True, 'Dense diagnostic proposal', False),
    ):
        c.setStrokeColor(color)
        c.setLineWidth(1.6)
        c.setDash([3, 2] if dashed else [])
        c.line(x, h-88, x+16, h-88)
        c.setDash([])
        marker(c, x+8, h-88, color, ref)
        draw_text(c, x+21, h-91, text, 7.5)
    draw_text(c, 26, h-109, section, 9.4, True)
    footer = 'Sources: PR191 returned candidate / PR192 audited evidence. Development review; no model promotion.'
    draw_text(c, 26, 19, footer, 7.1, color=MUTED)
    draw_text(c, w-64, 19, f'{page} / 5', 8.0, color=MUTED)
    c.linkURL('https://github.com/Siuuuers/dl/pull/191', (26, 16, 187, 27), relative=0, thickness=0)
    c.linkURL('https://github.com/Siuuuers/dl/pull/192', (190, 16, 330, 27), relative=0, thickness=0)


def row(c, case, image, top, panel_width):
    w, _ = A4
    x1, x2, image_height = 26, 26+panel_width+14, 80
    title = f"{case['case_id']} | Image {int(case['image'].split('_')[-1])}"
    title += f" / {case['reference_id'].split('/')[-1]}" if case['kind'] == 'miss' else f" / final A{case['final_output']['anchor']}"
    title += ' | ' + case['stage_label']
    draw_text(c, x1, top-9, title, 9.3, True, maximum=w-52)
    if case['reference'] is None:
        left_title = 'R111: no overlapping reference box'
    else:
        n = sum(p[2] == 2 for p in case['reference']['keypoints'])
        label = 'target' if case['kind'] == 'miss' else 'max-IoU comparison'
        left_title = f"R111 {case['reference_id'].split('/')[-1]}: {label}; {n} known corner" + ('' if n == 1 else 's')
    right_title = 'Candidate: dashed proposal + solid final' if case.get('dense_proposal') and case.get('final_output') else \
        'Candidate: dashed proposal, no overlapping final' if case.get('dense_proposal') else 'Candidate: retained extra output'
    draw_text(c, x1, top-21, left_title, 7.8, maximum=panel_width)
    draw_text(c, x2, top-21, right_title, 7.8, maximum=panel_width)
    left = [(case['reference'], YELLOW, True, False)] if case['reference'] else []
    right = []
    if case.get('dense_proposal'):
        right.append((case['dense_proposal']['prediction'], CYAN, False, True))
    if case.get('final_output'):
        right.append((case['final_output']['prediction'], MAGENTA, False, False))
    draw_panel(c, image, case['crop_xyxy'], x1, top-106, panel_width, image_height, left)
    draw_panel(c, image, case['crop_xyxy'], x2, top-106, panel_width, image_height, right)
    for i, line in enumerate(case['caption_lines']):
        draw_text(c, x1, top-118-i*10.3, line, 8.1, color=INK if i == 0 else MUTED, maximum=w-52)
    c.setStrokeColor(RULE)
    c.setLineWidth(.4)
    c.line(26, top-134, w-26, top-134)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('evidence', 'analysis', 'images', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    for name in ('evidence', 'analysis', 'images', 'output'):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    for directory, expected in ((args.evidence, PINNED_RETURN), (args.analysis, PINNED_ANALYSIS)):
        for relative, expected_sha in expected.items():
            assert sha(directory/relative) == expected_sha, relative
    staging = read(args.evidence/'staging.json')
    details = read(args.evidence/'evaluation/details.json.gz')
    returned_summary = read(args.evidence/'evaluation/summary.json')
    analysis = read(args.analysis/'summary.json')
    stages = read(args.analysis/'all-reference-stages.json.gz')['candidate']
    extras = read(args.analysis/'actual-extras.json')['candidate']
    assert returned_summary['source'] == SOURCE_COMMIT
    det = returned_summary['measurement']['references']['r111']['candidate']['one2one']['detection']
    assert [det[k] for k in ('fn', 'duplicate_fp', 'other_fp', 'gold_count', 'image_count')] == [10, 0, 15, 666, 20]
    source = staging['references']['r111']
    assert sha(args.evidence/'references/r111/manifest.json') == source['manifest_sha256']
    images = {r['id']: r for r in staging['roles']['candidate'] if r['split'] == 'val'}
    rasters, labels, image_receipts = {}, {}, {}
    for identity, record in sorted(images.items()):
        path = args.images/(identity+'.png')
        label_path = args.evidence/'references/r111/labels'/(identity+'.txt')
        assert sha(path) == record['image_sha256'], identity
        assert sha(label_path) == source['labels'][identity]['sha256'], identity
        rasters[identity] = Image.open(path).convert('RGB')
        assert rasters[identity].size == (1280, 720)
        labels[identity] = read_gold(label_path)
        image_receipts[identity] = {'image_sha256': sha(path), 'label_sha256': sha(label_path)}
    assert sum(map(len, labels.values())) == 666
    missed = sorted((x for x in stages if not x['detected']), key=lambda x: x['reference_id'])
    extras = sorted(extras, key=lambda x: (x['image'], x['prediction_index']))
    assert len(missed) == 10 and len(extras) == 15
    extra_ids = {(x['image'], x['anchor']): f'E{i:02}' for i, x in enumerate(extras, 1)}
    case_by_pi = {(c['image'], c['prediction_index']): c['reference_id']
                  for c in details['references']['r111']['candidate']['one2one']['cases'] if c['detected']}
    cases = []
    with np.load(args.evidence/'evaluation/native-stage-arrays.npz', allow_pickle=False) as archive:
        for number, audit in enumerate(missed, 1):
            identity, rid = audit['image'], audit['reference_id']
            gi = int(rid.rsplit('R', 1)[1])-1
            ref = labels[identity][gi]
            assert ref['bbox_xyxy'] == audit['reference_box']
            dense = archive[f'candidate/one2one/{identity}/decoded']
            eligible = audit['best_eligible_anchor'] is not None
            anchor = audit['best_eligible_anchor'] if eligible else audit['highest_iou_anchor']
            proposal = mapped(dense, anchor)
            overlap = iou(proposal['bbox_xyxy'], ref['bbox_xyxy'])
            expected_overlap = audit['best_eligible_iou'] if eligible else audit['highest_iou']
            assert abs(overlap-expected_overlap) < 1e-12
            assert (overlap >= .5) == eligible
            predicted = details['predictions']['candidate']['one2one'][identity]
            values = [iou(p['bbox_xyxy'], ref['bbox_xyxy']) for p in predicted]
            pi = max(range(len(values)), key=lambda i: (values[i], -i)) if values else None
            final = None
            if pi is not None and values[pi] > 0:
                final_anchor = details['final_anchor_ids']['candidate']['one2one'][identity][pi]
                relation = 'other extra '+extra_ids[(identity, final_anchor)] if (identity, final_anchor) in extra_ids else \
                    'matched '+case_by_pi[(identity, pi)].split('/')[-1]+', not this target'
                final = {'anchor': final_anchor, 'prediction_index': pi, 'prediction': predicted[pi],
                         'target_iou': values[pi], 'comparison_role': 'maximum-IoU overlapping final output', 'status': relation}
            stage_label = {'score': 'Below score cutoff', 'postclip_suppression': 'Eligible proposal suppressed',
                           'no_eligible_geometry': 'No eligible geometry'}[audit['earliest_failure']]
            first = f"Dense A{anchor}: score {proposal['confidence']:.3f}; IoU {overlap:.3f}. "
            if not eligible:
                first = f"Ineligible A{anchor}: score {proposal['confidence']:.3f}; maximum IoU {overlap:.3f} <0.50. No eligible box."
            elif audit['earliest_failure'] == 'score':
                first += 'No eligible box clears score >0.25.'
            else:
                assert final and any(link['anchor'] == anchor and link['suppressor_anchor'] == final['anchor'] for link in audit['suppression_links'])
                first += 'Suppressed by the solid final output.'
            second = f"Final A{final['anchor']}: score {final['prediction']['confidence']:.3f}; IoU {final['target_iou']:.3f}; {final['status']}." if final else 'No overlapping final output. Dashed boxes are diagnostic proposals, not delivered detections.'
            cases.append({'case_id': f'M{number:02}', 'kind': 'miss', 'image': identity, 'reference_id': rid,
                          'reference': ref, 'earliest_failure': audit['earliest_failure'], 'stage_label': stage_label,
                          'dense_proposal': {'anchor': anchor, 'prediction': proposal, 'target_iou': overlap, 'eligible': eligible,
                              'selection': 'maximum score among all eligible dense boxes' if eligible else 'maximum IoU among all dense boxes; ineligible'},
                          'final_output': final, 'caption_lines': [first, second]})
    for number, extra in enumerate(extras, 1):
        identity, prediction = extra['image'], extra['prediction']
        overlaps = [iou(prediction['bbox_xyxy'], r['bbox_xyxy']) for r in labels[identity]]
        gi = max(range(len(overlaps)), key=lambda i: (overlaps[i], -i)) if overlaps else None
        maximum = overlaps[gi] if gi is not None else 0.
        rid = f'{identity}/R{gi+1:03}' if maximum > 0 else None
        assert rid == extra['highest_reference_id'] and abs(maximum-extra['highest_reference_iou']) < 1e-12
        assert maximum < .5 and extra['category'] == 'other'
        ref = labels[identity][gi] if rid is not None else None
        compare = rid.split('/')[-1] if rid else 'no overlap'
        line = f"Final A{extra['anchor']}: score {prediction['confidence']:.3f}; maximum reference IoU {maximum:.3f} ({compare})."
        cases.append({'case_id': f'E{number:02}', 'kind': 'other_extra', 'image': identity,
                      'reference_id': rid, 'reference': ref, 'reference_role': 'maximum-IoU comparison only; no physical ownership claim',
                      'stage_label': 'Retained other extra', 'dense_proposal': None,
                      'final_output': {'anchor': extra['anchor'], 'prediction_index': extra['prediction_index'],
                                       'prediction': prediction, 'maximum_reference_iou': maximum, 'status': 'other extra'},
                      'caption_lines': [line, 'No reference reaches matching IoU 0.50. The comparison label does not assign physical ownership.']})
    assert len(cases) == 25 and len({x['case_id'] for x in cases}) == 25
    panel_width = (A4[0]-52-14)/2
    for index, case in enumerate(cases):
        case['page'] = index//5+1
        case['row'] = index%5+1
        case['crop_xyxy'] = crop_for(case, panel_width/80)
        region = rasters[case['image']].crop(tuple(case['crop_xyxy']))
        case['crop_rgb_sha256'] = hashlib.sha256(region.tobytes()).hexdigest()
        case['crop_size'] = list(region.size)
        case['image_sha256'] = image_receipts[case['image']]['image_sha256']
        case['label_sha256'] = image_receipts[case['image']]['label_sha256']
    pdf_path = args.output/PDF_NAME
    c = canvas.Canvas(str(pdf_path), pagesize=A4, pageCompression=1, invariant=1)
    c.setTitle('R115 - all ten missed fronts and fifteen other extras')
    c.setAuthor('Cassette detection research')
    c.setSubject('Original-pixel comparison of frozen R111 labels and saved R113 candidate predictions')
    for page in range(1, 6):
        subset = cases[(page-1)*5:page*5]
        section = f"Misses {subset[0]['case_id']}-{subset[-1]['case_id']} | Dashed proposals are not final outputs." if page <= 2 else \
            f"Extras {subset[0]['case_id']}-{subset[-1]['case_id']} | Reference comparison is by maximum IoU only."
        header(c, page, section)
        for index, case in enumerate(subset):
            row(c, case, rasters[case['image']], A4[1]-123-index*136, panel_width)
        c.showPage()
    c.save()
    manifest = {'schema': 'r115-cropped-misses-extras-review-v1', 'pdf': PDF_NAME, 'pages': 5,
        'counts': {'misses': 10, 'duplicate_extras': 0, 'other_extras': 15, 'cases_per_page': 5},
        'scope': 'Candidate primary one2one; unchanged R111 666 fronts over all 20 development images',
        'return_commit': RETURN_COMMIT, 'audit_commit': AUDIT_COMMIT, 'execution_source_commit': SOURCE_COMMIT,
        'input_directories': {name: str(getattr(args, name)) for name in ('evidence', 'analysis', 'images')},
        'input_hashes': {'return': PINNED_RETURN, 'analysis': PINNED_ANALYSIS},
        'all_twenty_original_images_verified': image_receipts,
        'rendering': {'image_treatment': 'integer crop only; original RGB bytes embedded without resampling or color adjustment',
            'embedded_fonts': {name: {'file': path.name, 'sha256': sha(path)} for name, path in FONT_FILES.items()},
            'matching_crops_per_row': True, 'overlays': 'PDF vector boxes and points',
            'reference_known_corners_only': True, 'unknown_reference_corners_drawn': False,
            'predicted_corner_rule': 'finite, in-frame, confidence >=0.50; neither hidden nor low-confidence corners are invented',
            'final_outputs': 'solid magenta', 'dense_proposals': 'dashed cyan; explicitly not final detections',
            'reference': 'yellow box and diamond known corners',
            'miss_final_selection': 'maximum-IoU overlapping final output, if any',
            'extra_reference_selection': 'maximum-IoU reference if positive overlap, otherwise none; not physical ownership'},
        'case_mapping': cases, 'generator_sha256': sha(Path(__file__)), 'pdf_sha256': sha(pdf_path),
        'pdf_bytes': pdf_path.stat().st_size, 'new_model_loads': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0}
    (args.output/'case-manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps({'pdf': str(pdf_path), 'pages': 5, 'cases': len(cases), 'sha256': manifest['pdf_sha256'], 'bytes': manifest['pdf_bytes']}, indent=2))


if __name__ == '__main__':
    main()
