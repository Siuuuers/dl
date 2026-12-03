#!/usr/bin/env python3
"""Build a two-page, original-pixel review of the frozen R116 box amendments.

No model is imported, loaded, or called. Every intersecting reference and saved
final candidate prediction is included, even when its box center is off-crop.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image
from pypdf import PdfReader, PdfWriter
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


PDF_NAME = 'marked-front-amendments-r116.pdf'
REFERENCE_SHA = 'db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d'
DETAILS_SHA = '98534eff3b5939019ac4731b045321ea68f8b4eae4f9bfff650076917ac84f0a'
INDEPENDENT_SHA = '16931df30b169a14fb5c93992ee0b85ca3363b5594566099fe10148050bebf98'
INK = colors.HexColor('#172A3A')
MUTED = colors.HexColor('#536574')
RULE = colors.HexColor('#C8D4DD')
OLD = colors.HexColor('#FFD43B')
NEW = colors.HexColor('#06AD92')
PRED = colors.HexColor('#D719A4')
WHITE = colors.white
FONT_FILES = {
    name: Path(reportlab.__file__).resolve().parent / 'fonts' / file
    for name, file in (('ReviewSans', 'Vera.ttf'), ('ReviewSans-Bold', 'VeraBd.ttf'))
}
for name, file in FONT_FILES.items():
    pdfmetrics.registerFont(TTFont(name, str(file)))

CASES = [
    {
        'image': 'new_000053', 'screenshot': '478284.jpg', 'source_case': 'E07',
        'crop': [570, 0, 810, 64], 'focus_anchor': 246,
        'focus_ids': ['R001', 'R022'],
        'title': 'Image 53 | The green wedge is already R022',
        'change': 'Purple R001: right edge 749.13 to 752. Green R022: retain its existing box and known left corner.',
        'note': 'Keep R001 at the top frame edge. A thick stroke does not establish a new boundary at y = 4.',
        'raw_note': 'Original crop [570, 0, 810, 64]; no enhancement.',
        'reference_badge_centers': {'R001': [707, 22], 'R002': [603, 32], 'R004': [603, 55],
                                    'R005': [707, 46], 'R008': [707, 60], 'R022': [663, 4]},
        'prediction_badge_centers': {'A15163': [708, 59], 'A15002': [708, 46], 'A14915': [603, 32],
                                     'A15075': [603, 55], 'A14842': [707, 24], 'A246': [687, 7]},
    },
    {
        'image': 'new_000088', 'screenshot': '478285.jpg', 'source_case': 'E12',
        'crop': [666, 424, 906, 488], 'focus_anchor': 17089,
        'focus_ids': ['R050', 'R051'],
        'title': 'Image 88 | The purple lower front is already R051',
        'change': 'R050 bottom: 461.37 to 455.5. R051 left: 802 to 808; top: 451.99 to 455.5. Other sides stay fixed.',
        'note': 'R050 and R051 keep their observed right corners. Neither hidden left corner is inferred.',
        'raw_note': 'Original crop [666, 424, 906, 488]; no enhancement.',
        'reference_badge_centers': {'R046': [704, 428], 'R047': [704, 441], 'R048': [704, 460],
                                    'R049': [789, 429], 'R050': [818, 447], 'R051': [819, 465]},
        'prediction_badge_centers': {'A16843': [702, 427.5], 'A17003': [701, 442], 'A9367': [701, 461],
                                     'A16849': [787, 428], 'A17009': [775, 441.5], 'A9221': [819, 442.5],
                                     'A17089': [775, 469], 'A9541': [816, 468]},
    },
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def encoded(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def intersects(box, crop):
    return min(box[2], crop[2]) > max(box[0], crop[0]) and min(box[3], crop[3]) > max(box[1], crop[1])


def read_labels(path):
    result = []
    for index, line in enumerate(path.read_text().splitlines(), 1):
        row = list(map(float, line.split()))
        assert len(row) == 11 and row[0] == 0 and row[7] in (0, 2) and row[10] in (0, 2)
        _, x, y, w, h, lx, ly, lv, rx, ry, rv = row
        result.append({
            'reference_id': f'R{index:03}',
            'bbox_xyxy': [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
            'keypoints': [[lx*1280, ly*720, int(lv)], [rx*1280, ry*720, int(rv)]],
            'source_row': line,
        })
    return result


def in_crop(point, crop):
    return crop[0] <= point[0] < crop[2] and crop[1] <= point[1] < crop[3]


def point_accepted(point, reference):
    return (point[2] == 2) if reference else (
        all(math.isfinite(x) for x in point)
        and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5
    )


def draw_text(c, x, y, text, size=8.2, bold=False, color=INK, max_width=None):
    font = 'ReviewSans-Bold' if bold else 'ReviewSans'
    if max_width is not None:
        assert pdfmetrics.stringWidth(text, font, size) <= max_width + .01, text
    c.setFillColor(color)
    c.setFont(font, size)
    c.drawString(x, y, text)


def fit_image(c, image, x, y, width, height):
    if isinstance(image, Path):
        with Image.open(image) as source:
            thumbnail = source.convert('RGB')
        # Only the source-mark thumbnail is reduced to 144 dpi on the PDF.
        # The native scientific crops below retain every original RGB pixel.
        thumbnail.thumbnail((round(width*2), round(height*2)), Image.Resampling.LANCZOS)
        iw, ih = thumbnail.size
        reader = ImageReader(thumbnail)
    else:
        iw, ih = image.size
        reader = ImageReader(image)
    scale = min(width / iw, height / ih)
    w, h = iw * scale, ih * scale
    c.drawImage(reader, x+(width-w)/2, y+(height-h)/2, w, h)


def marker(c, x, y, color, reference):
    c.setStrokeColor(INK)
    c.setFillColor(color)
    c.setLineWidth(.45)
    if reference:
        p = c.beginPath()
        p.moveTo(x, y+2.3)
        p.lineTo(x+2.3, y)
        p.lineTo(x, y-2.3)
        p.lineTo(x-2.3, y)
        p.close()
        c.drawPath(p, fill=1, stroke=1)
    else:
        c.circle(x, y, 2, stroke=1, fill=1)


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def place_label(clipped_box, text_width, panel, occupied, index):
    """Place a small badge inside the crop, including for off-crop box centers."""
    bx0, by0, bx1, by1 = clipped_box
    px0, py0, px1, py1 = panel
    width, height = text_width + 6, 10
    xs = [bx0+3, bx1-width-3, (bx0+bx1-width)/2]
    ys = [by1-height-3, by0+3, (by0+by1-height)/2]
    choices = []
    for k, (xx, yy) in enumerate((xx, yy) for yy in ys for xx in xs):
        xx = min(max(xx, px0+2), px1-width-2)
        yy = min(max(yy, py0+2), py1-height-2)
        box = [xx, yy, xx+width, yy+height]
        cost = sum(overlap(box, other) for other in occupied)
        choices.append((cost, k, box))
    _, _, box = min(choices, key=lambda item: (item[0], item[1]))
    occupied.append(box)
    return box


def panel(c, image, crop, x, y, width, height, records, color, reference, focus_ids=(), preferred=None):
    assert abs(width / height - (crop[2]-crop[0])/(crop[3]-crop[1])) < 1e-9
    region = image.crop(tuple(crop))
    scale = width / region.width
    c.drawImage(ImageReader(region), x, y, width, height)

    def transform(u, v):
        return x+(u-crop[0])*scale, y+height-(v-crop[1])*scale

    c.saveState()
    clip = c.beginPath()
    clip.rect(x, y, width, height)
    c.clipPath(clip, stroke=0, fill=0)
    tag_boxes = []
    for record in records:
        b = record['bbox_xyxy']
        u0, v0 = transform(b[0], b[1])
        u1, v1 = transform(b[2], b[3])
        key = record['reference_id'] if reference else record['anchor']
        heavy = key in focus_ids
        c.setStrokeColor(INK)
        c.setLineWidth(1.75 if heavy else 1.35)
        c.rect(u0, v1, u1-u0, v0-v1, fill=0, stroke=1)
        c.setStrokeColor(color)
        c.setLineWidth(1.12 if heavy else .72)
        c.rect(u0, v1, u1-u0, v0-v1, fill=0, stroke=1)
        for point in record['keypoints']:
            if point_accepted(point, reference) and in_crop(point, crop):
                marker(c, *transform(point[0], point[1]), color, reference)
        clipped = [max(u0, x), max(v1, y), min(u1, x+width), min(v0, y+height)]
        label = record['reference_id'] if reference else f"A{record['anchor']}"
        tag_boxes.append((record, clipped, label, heavy))
    c.restoreState()

    # Badges are drawn after clipping is restored so labels cannot be cropped out.
    occupied, receipt = [], []
    for index, (record, clipped, label, heavy) in enumerate(tag_boxes):
        font = 'ReviewSans-Bold' if heavy else 'ReviewSans'
        tw = pdfmetrics.stringWidth(label, font, 6.6)
        if preferred and label in preferred:
            bx, by = transform(*preferred[label])
            bx = min(max(bx-(tw+6)/2, x+2), x+width-tw-8)
            by = min(max(by-5, y+2), y+height-12)
            box = [bx, by, bx+tw+6, by+10]
            assert not any(overlap(box, other) > 0 for other in occupied), label
            occupied.append(box)
        else:
            box = place_label(clipped, tw, [x, y, x+width, y+height], occupied, index)
        assert x <= box[0] and y <= box[1] and box[2] <= x+width and box[3] <= y+height
        c.setFillColor(WHITE)
        c.setStrokeColor(color)
        c.setLineWidth(.65)
        c.roundRect(box[0], box[1], box[2]-box[0], box[3]-box[1], 2, fill=1, stroke=1)
        draw_text(c, box[0]+3, box[1]+2.2, label, 6.6, heavy)
        receipt.append({'id': label, 'badge_xyxy_pdf_points': box, 'badge_not_clipped': True})
    c.setStrokeColor(RULE)
    c.setLineWidth(.45)
    c.rect(x, y, width, height, fill=0, stroke=1)
    return receipt


def page(c, case, image, screenshot, page_number):
    width, height = A4
    margin, usable = 28, width-56
    crop, refs = case['crop_xyxy'], case['references']
    ph = usable * (crop[3]-crop[1])/(crop[2]-crop[0])
    draw_text(c, margin, height-28, 'ANNOTATION REVIEW  /  R116', 8, True, NEW)
    draw_text(c, width-122, height-28, '03 Dec 2026', 8, color=MUTED)
    draw_text(c, margin, height-51, case['title'], 16.2, True, max_width=usable)
    draw_text(c, margin, height-69, case['change'], 8.05, max_width=usable)
    draw_text(c, margin, height-85, case['note'], 7.7, color=MUTED, max_width=usable)

    draw_text(c, margin, height-105, 'USER MARKS  /  source screenshot', 8.2, True)
    draw_text(c, 264, height-105, 'ORIGINAL PIXELS  /  shared review crop', 8.2, True)
    fit_image(c, screenshot, margin, 639, 216, 89)
    region = image.crop(tuple(crop))
    fit_image(c, region, 264, 639, usable-236, 89)
    draw_text(c, margin, 628, 'Source-mark thumbnail; text describes the R115 view.', 7, color=MUTED)
    draw_text(c, 264, 628, case['raw_note'], 7, color=MUTED)

    ids = [r['reference_id'] for r in refs]
    receipts = {}
    for key, title, top, color in (
        ('before', 'R111  /  all intersecting reference boxes and observed corners', 598, OLD),
        ('after', 'R116  /  corrected reference; the same object identities and corners', 409, NEW),
    ):
        draw_text(c, margin, top+13, title, 9.1, True, max_width=usable)
        records = [dict(r[key], reference_id=r['reference_id']) for r in refs]
        receipts[key] = panel(c, image, crop, margin, top-ph, usable, ph, records, color, True,
                              case['focus_ids'], case['reference_badge_centers'])
        draw_text(c, margin, top-ph-12,
                  'Local IDs: '+', '.join(ids)+'. Diamonds: visible reference corners only.', 7.4, color=MUTED, max_width=usable)

    draw_text(c, margin, 233, 'SAVED CANDIDATE  /  boxes: confidence > 0.25; circles: keypoint confidence >= 0.50', 8.7, True, max_width=usable)
    predictions = [dict(r['prediction'], anchor=r['anchor']) for r in case['predictions']]
    receipts['predictions'] = panel(c, image, crop, margin, 220-ph, usable, ph, predictions, PRED, False,
                                    [case['focus_anchor']], case['prediction_badge_centers'])
    items = [f"A{r['anchor']} {r['prediction']['confidence']:.3f}" for r in case['predictions']]
    # Independent of crop intersection center: every included output is listed.
    for i in range(0, len(items), 4):
        draw_text(c, margin, 220-ph-12-11*(i//4), '  |  '.join(items[i:i+4]), 7.0, color=PRED, max_width=usable)

    c.setStrokeColor(RULE)
    c.line(margin, 40, width-margin, 40)
    draw_text(c, margin, 29, 'Across 2 pages: 3 boxes amended | 0 added/deleted | no corner changes or inferences | predictions fixed; no trained gain.', 6.4, color=MUTED, max_width=usable)
    draw_text(c, margin, 18, f"Image SHA256 {case['image_sha256'][:16]}...  |  Sources and coordinates: embedded JSON / case-manifest.json", 6.2, color=MUTED)
    draw_text(c, width-52, 18, f'{page_number} / 2', 7, True)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--details', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    output = args.output.resolve() if args.output else root/'docs/thesis/evidence/annotation-assignment-r116/marked-review'
    output.mkdir(parents=True, exist_ok=True)
    evidence = root/'docs/thesis/evidence/annotation-assignment-r116'
    new_reference = root/'data/reviews/fronts-2026-12-03-r116'
    old_reference = root/'data/reviews/fronts-2026-12-03-r111'
    manifest_path = new_reference/'manifest.json'
    independent_path = evidence/'reference/independent-review/independent-review.json'
    assert sha(manifest_path) == REFERENCE_SHA
    assert sha(args.details) == DETAILS_SHA
    assert sha(independent_path) == INDEPENDENT_SHA
    manifest = read(manifest_path)
    mapping_path = evidence/'reference/mapping.json'
    assert sha(mapping_path) == manifest['mapping_sha256']
    mapping = read(mapping_path)
    details = read(args.details)
    prior_path = root/mapping['prior_pdf_case_manifest']
    assert sha(prior_path) == mapping['prior_pdf_case_manifest_sha256']
    prior = read(prior_path)
    prior_pdf = prior_path.parent/prior['pdf']
    assert sha(prior_pdf) == prior['pdf_sha256']
    assert manifest['expected_counts']['changed_existing_fronts'] == 3
    assert manifest['expected_counts']['added_fronts'] == manifest['expected_counts']['deleted_fronts'] == 0
    attachment_by_name = {x['filename']: x for x in mapping['attachments']}
    cases, images, screenshots = [], {}, {}
    for config in CASES:
        identity, crop = config['image'], config['crop']
        image_path = args.images/(identity+'.png')
        file_info = manifest['files'][identity]
        old_path, new_path = old_reference/'labels'/(identity+'.txt'), new_reference/'labels'/(identity+'.txt')
        assert sha(image_path) == file_info['image_sha256']
        assert sha(old_path) == file_info['parent_sha256'] and sha(new_path) == file_info['sha256']
        before, after = read_labels(old_path), read_labels(new_path)
        assert len(before) == len(after) == file_info['rows']
        for old, new in zip(before, after):
            assert old['source_row'].split()[5:] == new['source_row'].split()[5:]
        refs = []
        for old, new in zip(before, after):
            if not (intersects(old['bbox_xyxy'], crop) or intersects(new['bbox_xyxy'], crop)):
                continue
            key = old['reference_id']
            refs.append({'reference_id': key, 'before': old, 'after': new,
                         'box_changed': old['source_row'] != new['source_row'],
                         'before_center_outside_crop': not in_crop([(old['bbox_xyxy'][0]+old['bbox_xyxy'][2])/2,
                             (old['bbox_xyxy'][1]+old['bbox_xyxy'][3])/2], crop),
                         'visible_corner_slots_in_crop': [i for i, point in enumerate(new['keypoints']) if point[2] == 2 and in_crop(point, crop)]})
        final = details['predictions']['candidate']['one2one'][identity]
        anchors = details['final_anchor_ids']['candidate']['one2one'][identity]
        assert len(final) == len(anchors)
        predictions = [{'prediction_index': i, 'anchor': anchor, 'prediction': prediction}
                       for i, (prediction, anchor) in enumerate(zip(final, anchors)) if intersects(prediction['bbox_xyxy'], crop)]
        assert config['focus_anchor'] in [p['anchor'] for p in predictions]
        assert all(p['prediction']['confidence'] > .25 for p in predictions)
        screenshot_path = evidence/'reference/user-marks'/config['screenshot']
        assert sha(screenshot_path) == attachment_by_name[config['screenshot']]['sha256']
        image = Image.open(image_path).convert('RGB')
        assert image.size == (1280, 720)
        source_case = next(x for x in prior['case_mapping'] if x['case_id'] == config['source_case'])
        assert source_case['image'] == identity
        case = {**config, 'page': len(cases)+1, 'crop_xyxy': crop, 'crop_size': [crop[2]-crop[0], crop[3]-crop[1]],
                'crop_rgb_sha256': hashlib.sha256(image.crop(tuple(crop)).tobytes()).hexdigest(),
                'screenshot_sha256': sha(screenshot_path), 'image_sha256': sha(image_path),
                'r111_label_sha256': sha(old_path), 'r116_label_sha256': sha(new_path),
                'references': refs, 'predictions': predictions,
                'prior_r115_crop_xyxy': source_case['crop_xyxy'],
                'source_selection': 'All boxes with positive-area intersection with the crop; no center-in-crop restriction.',
                'prediction_status': 'Unchanged saved final candidate one2one outputs; not new inference.'}
        cases.append(case)
        images[identity], screenshots[identity] = image, screenshot_path
    assert {r['reference_id'] for r in cases[0]['references']} >= {'R001', 'R022'}
    assert {r['reference_id'] for r in cases[1]['references']} >= {'R049', 'R050', 'R051'}
    input_manifest = {
        'schema': 'r116-marked-front-review-inputs-v1', 'pages': 2,
        'scope': 'Three development-reference box amendments; no new instances or corner changes; saved predictions unchanged.',
        'source_commit': '61070af53b768fdc22325a7b978dce2f73429702',
        'input_hashes': {'r116_manifest': sha(manifest_path), 'mapping': sha(mapping_path),
                         'independent_review': sha(independent_path), 'returned_details': sha(args.details),
                         'r115_case_manifest': sha(prior_path), 'preserved_r115_pdf': sha(prior_pdf)},
        'reference_counts': manifest['expected_counts'], 'cases': cases,
        'rendering': {'native_review_crops_preserve_original_rgb_pixels': True, 'no_color_adjustment': True, 'overlays': 'PDF vectors',
                      'source_mark_thumbnail': '144 dpi on-page Lanczos thumbnail; full original attachment retained separately and hashed',
                      'final_box_confidence_rule': 'strict confidence > 0.25',
                      'unknown_reference_corners_drawn': False, 'predicted_corner_min_confidence': .5,
                      'all_intersecting_reference_ids_drawn_and_listed': True,
                      'all_intersecting_final_prediction_anchors_drawn_and_listed': True,
                      'reference_colors': {'r111': OLD.hexval(), 'r116': NEW.hexval()}, 'prediction_color': PRED.hexval(),
                      'fonts': {name: {'file': file.name, 'sha256': sha(file)} for name, file in FONT_FILES.items()}},
        'generator_sha256': sha(Path(__file__)), 'new_model_loads': 0, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
    }
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4, pageCompression=1, invariant=1)
    c.setTitle('R116 - marked front amendments with all neighboring labels')
    c.setAuthor('Cassette detection research')
    c.setSubject('Original pixels, user marks, old and corrected reference, and unchanged saved candidate outputs')
    placement_receipts = []
    for number, case in enumerate(cases, 1):
        placement_receipts.append(page(c, case, images[case['image']], screenshots[case['image']], number))
        c.showPage()
    c.save()
    input_manifest['badge_placement_receipts'] = placement_receipts
    embedded_bytes = encoded(input_manifest)
    writer = PdfWriter()
    writer.clone_document_from_reader(PdfReader(io.BytesIO(buffer.getvalue())))
    writer.add_attachment('inputs-and-cases.json', embedded_bytes)
    pdf_path = output/PDF_NAME
    with pdf_path.open('wb') as stream:
        writer.write(stream)
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 2
    assert reader.attachments['inputs-and-cases.json'][0] == embedded_bytes
    result = {**input_manifest, 'pdf': PDF_NAME, 'pdf_sha256': sha(pdf_path), 'pdf_bytes': pdf_path.stat().st_size,
              'embedded_manifest_filename': 'inputs-and-cases.json', 'embedded_manifest_sha256': hashlib.sha256(embedded_bytes).hexdigest(),
              'r115_pdf_unchanged_after_build': sha(prior_pdf) == prior['pdf_sha256']}
    assert result['r115_pdf_unchanged_after_build']
    (output/'case-manifest.json').write_bytes(encoded(result))
    (output/'README.md').write_text(
        '# R116 marked-front amendment review\n\n'
        'Two pages, one per marked photograph. Original source screenshots, unchanged native pixels, '
        'all intersecting R111/R116 references and unchanged saved candidate one-to-one predictions are shown. '
        'Existing R022 and R051 are explicitly included. Three existing boxes change; no row or corner is added or deleted.\n\n'
        'Run the generator with `--images PATH_TO_ORIGINAL_VAL_PNGS --details PATH_TO_RETURNED_evaluation/details.json.gz`. '
        'Pinned hashes, crop coordinates, full reference/prediction records, unclipped label placements and image RGB hashes '
        'are recorded in `case-manifest.json` and embedded in the PDF as `inputs-and-cases.json`.\n\n'
        'The review does not infer hidden corners, run a model or demonstrate a training gain. '
        'The R115 five-page PDF is preserved. The R116 crop is wider than the source screenshot crop to expose neighboring boxes.\n'
    )
    print(json.dumps({'pdf': str(pdf_path), 'sha256': result['pdf_sha256'], 'bytes': result['pdf_bytes'],
                      'references_per_page': [len(x['references']) for x in cases],
                      'predictions_per_page': [len(x['predictions']) for x in cases]}, indent=2))


if __name__ == '__main__':
    main()
