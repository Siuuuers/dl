#!/usr/bin/env python3
"""Build the complete R109 original-pixel failure atlas from saved R104 evidence.

The PDF contains every supplied-start one2one miss and extra. It performs no
model call, changes no annotation and does not reinterpret unknown corners.
Image crops are losslessly embedded; all diagnostic marks are PDF vectors.
Optional notes supply measured properties and eight prespecified controls.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import re
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


PAGE_W, PAGE_H = 595.0, 1050.0
MARGIN = 34.0
CONTENT_W = PAGE_W - 2 * MARGIN
INK = colors.HexColor('#172431')
MUTED = colors.HexColor('#536373')
PALE = colors.HexColor('#edf2f4')
ORANGE = colors.HexColor('#d96800')
PURPLE = colors.HexColor('#8b2c9c')
BLUE = colors.HexColor('#0066b8')
RED = colors.HexColor('#c72636')
TEAL = colors.HexColor('#08766f')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(path):
    path = Path(path)
    stored = path.read_bytes()
    return gzip.decompress(stored) if path.suffix == '.gz' else stored


def read_json(path):
    return json.loads(json_bytes(path))


def register_fonts():
    base = Path('/usr/share/fonts/truetype/dejavu')
    pdfmetrics.registerFont(TTFont('Atlas', str(base / 'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('AtlasBold', str(base / 'DejaVuSans-Bold.ttf')))
    pdfmetrics.registerFontFamily('Atlas', normal='Atlas', bold='AtlasBold')


def text(pdf, x, y, value, size=10, color=INK, bold=False):
    pdf.setFillColor(color)
    pdf.setFont('AtlasBold' if bold else 'Atlas', size)
    pdf.drawString(x, y, str(value))


def paragraph(pdf, value, x, top, width, size=10.5, leading=14.2,
              color=INK, max_height=None):
    """Place text without clipping; fail if the promised layout cannot hold it."""
    value = re.sub(r'\b([Aa]ll)(?=\d)', r'\1 ', value)
    value = value.replace('1 eligible controls', '1 eligible control')
    style = ParagraphStyle('atlas', fontName='Atlas', fontSize=size,
                           leading=leading, textColor=color, spaceAfter=0)
    p = Paragraph(value, style)
    _, height = p.wrap(width, 2000)
    if max_height is not None and height > max_height + .1:
        raise ValueError(f'Text exceeds allocated space ({height:.1f}>{max_height:.1f}): {value[:200]}')
    p.drawOn(pdf, x, top-height)
    return top-height


def line(pdf, y, color=PALE):
    pdf.setStrokeColor(color)
    pdf.setLineWidth(.7)
    pdf.line(MARGIN, y, PAGE_W-MARGIN, y)


def short_ref(rid):
    return rid.rsplit('/', 1)[-1] if rid else 'none'


def box_size(box):
    return box[2]-box[0], box[3]-box[1]


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    denominator = max(0, a[2]-a[0])*max(0, a[3]-a[1]) + max(0, b[2]-b[0])*max(0, b[3]-b[1]) - intersection
    return intersection/denominator if denominator > 0 else 0.


def intersects(a, b):
    return a[2] >= b[0] and a[0] <= b[2] and a[3] >= b[1] and a[1] <= b[3]


def crop_for(boxes):
    x0, y0 = min(x[0] for x in boxes), min(x[1] for x in boxes)
    x1, y1 = max(x[2] for x in boxes), max(x[3] for x in boxes)
    w, h = max(170., (x1-x0)*1.5), max(100., (y1-y0)*1.8)
    cx, cy = (x0+x1)/2, (y0+y1)/2
    return [max(0, math.floor(cx-w/2)), max(0, math.floor(cy-h/2)),
            min(1280, math.ceil(cx+w/2)), min(720, math.ceil(cy+h/2))]


def score(value):
    return f'{value:.6f}' if value < .001 else f'{value:.4f}'


def border_text(box):
    edges = [s for s, val, bound in [('left', box[0], 0), ('top', box[1], 0),
                                    ('right', box[2], 1280), ('bottom', box[3], 720)]
             if abs(val-bound) <= 1.0]
    return ', '.join(edges) if edges else 'none within 1 px'


def note_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def case_notes_dict(notes):
    if 'case_notes' in notes:
        return notes['case_notes']
    if 'cases' in notes and isinstance(notes['cases'], dict):
        return notes['cases']
    return {key: value for key, value in notes.items()
            if key.startswith(('miss_', 'extra_'))}


def draw_label(pdf, value, x, y, color, bounds, size=8.3):
    width = pdfmetrics.stringWidth(value, 'AtlasBold', size) + 5
    x = min(max(x, bounds[0]), bounds[2]-width)
    y = min(max(y, bounds[1]+1), bounds[3]-size-3)
    pdf.setFillColor(colors.Color(1, 1, 1, alpha=.90))
    pdf.rect(x, y, width, size+4, fill=1, stroke=0)
    text(pdf, x+2.5, y+2, value, size=size, color=color, bold=True)


def draw_view(pdf, image, crop, rect, references=(), predictions=(), focus_id=None,
              draw_points=True, label_predictions=True, context_only=False):
    """Draw an unchanged source crop and vector marks in the same pixel mapping."""
    x, y, w, h = rect
    sw, sh = crop[2]-crop[0], crop[3]-crop[1]
    factor = min(w/sw, h/sh)
    dw, dh = sw*factor, sh*factor
    dx, dy = x+(w-dw)/2, y+(h-dh)/2
    pdf.setFillColor(colors.HexColor('#f4f6f7'))
    pdf.roundRect(x, y, w, h, 3, fill=1, stroke=0)
    source = image.crop(tuple(crop))
    pdf.drawImage(ImageReader(source), dx, dy, dw, dh, mask='auto')
    pdf.saveState()
    path = pdf.beginPath(); path.rect(dx, dy, dw, dh)
    pdf.clipPath(path, stroke=0, fill=0)
    def xy(px, py):
        return dx+(px-crop[0])*factor, dy+(crop[3]-py)*factor
    bounds = (dx, dy, dx+dw, dy+dh)
    # Draw the focus last so a neighbouring rectangle's ID cannot obscure it.
    for ref in sorted(references, key=lambda r: r['id'] == focus_id):
        if not intersects(ref['bbox_xyxy'], crop):
            continue
        focus = ref['id'] == focus_id
        a, b, c, d = ref['bbox_xyxy']
        bx, by = xy(a, d)
        pdf.setStrokeColor(ORANGE)
        pdf.setLineWidth(1.45 if focus else .65)
        pdf.setDash()
        pdf.rect(bx, by, (c-a)*factor, (d-b)*factor, fill=0, stroke=1)
        if not context_only and (focus or (c-a)*factor > 30):
            draw_label(pdf, short_ref(ref['id']), bx+1, by+(d-b)*factor-12,
                       ORANGE, bounds, size=9.0 if focus else 7.0)
    for j, pred in enumerate(predictions):
        if not pred or not intersects(pred['bbox_xyxy'], crop):
            continue
        col = RED if pred.get('category') in ('duplicate', 'other') and pred.get('returned') else BLUE
        a, b, c, d = pred['bbox_xyxy']; bx, by = xy(a, d)
        pdf.setStrokeColor(col); pdf.setLineWidth(1.25)
        pdf.setDash(4, 2.3)
        pdf.rect(bx, by, (c-a)*factor, (d-b)*factor, fill=0, stroke=1)
        pdf.setDash()
        if label_predictions:
            anchor = f'A{pred["anchor"]}'
            # Keep output IDs below the box, away from annotated lower corners.
            draw_label(pdf, anchor, bx+1, by-14-(j % 2)*12, col, bounds, size=8.0)
        if draw_points:
            for number, (px, py, confidence) in enumerate(pred['keypoints'], 1):
                qx, qy = xy(px, py)
                pdf.setStrokeColor(col); pdf.setLineWidth(1.0)
                if confidence >= .5:
                    pdf.setFillColor(col)
                    pdf.rect(qx-2.2, qy-2.2, 4.4, 4.4, fill=1, stroke=1)
                else:
                    pdf.circle(qx, qy, 2.8, fill=0, stroke=1)
                    pdf.line(qx-2.0, qy-2.0, qx+2.0, qy+2.0)
    # Known reference points stay visible even when a prediction is coincident.
    if draw_points:
        for ref in references:
            if ref['id'] != focus_id or not intersects(ref['bbox_xyxy'], crop):
                continue
            for number, (px, py, visibility) in enumerate(ref['keypoints'], 1):
                if visibility <= 0:
                    continue
                qx, qy = xy(px, py)
                pdf.setFillColor(PURPLE); pdf.setStrokeColor(colors.white)
                pdf.setLineWidth(.6)
                pdf.circle(qx, qy, 3.1, fill=1, stroke=1)
                draw_label(pdf, f'k{number}', qx+3, qy+5, PURPLE, bounds, size=7.0)
    pdf.restoreState()
    return {'crop_xyxy':crop, 'native_width':sw, 'native_height':sh,
            'pdf_points_per_source_pixel':factor,
            'raw_rgb_sha256':hashlib.sha256(source.convert('RGB').tobytes()).hexdigest()}


def draw_locator(pdf, image, crop, x, top, width=156):
    height = width*720/1280
    pdf.drawImage(ImageReader(image), x, top-height, width, height, mask='auto')
    factor = width/1280
    pdf.setStrokeColor(colors.white); pdf.setLineWidth(3.6)
    pdf.rect(x+crop[0]*factor, top-crop[3]*factor,
             (crop[2]-crop[0])*factor, (crop[3]-crop[1])*factor, stroke=1)
    pdf.setStrokeColor(RED); pdf.setLineWidth(1.6)
    pdf.rect(x+crop[0]*factor, top-crop[3]*factor,
             (crop[2]-crop[0])*factor, (crop[3]-crop[1])*factor, stroke=1)


def caption(pdf, title, y, subtitle=None):
    text(pdf, MARGIN, y, title, size=11.0, bold=True)
    if subtitle:
        text(pdf, PAGE_W-MARGIN-pdfmetrics.stringWidth(subtitle, 'Atlas', 8.0),
             y, subtitle, size=8.0, color=MUTED)


class Atlas:
    def __init__(self, data, images, notes, output, inventory_path, notes_path):
        self.data, self.images, self.notes = data, images, notes
        self.case_notes = case_notes_dict(notes)
        self.controls = [(i, case, self.case_notes[case['key']]['control'])
                         for i, case in enumerate(data['cases'], 1)
                         if self.case_notes.get(case['key'], {}).get('control')]
        if self.controls and len(self.controls) != 8:
            raise ValueError('The complete paired-control edition requires all eight miss controls.')
        if any(case['kind'] != 'miss' for _, case, _ in self.controls):
            raise ValueError('Only missed references receive a paired control in this atlas.')
        self.output = output
        self.page = 0
        self.total_pages = 3+len(data['cases'])+len(self.controls)+2
        self.pdf = canvas.Canvas(str(output), pagesize=(PAGE_W, PAGE_H),
                                 pageCompression=1, invariant=1)
        self.pdf.setTitle('R109 | Missed and extra cassette fronts | Complete original-pixel atlas')
        self.pdf.setAuthor('Embedding cassette research project')
        self.pdf.setSubject('R102 references, fixed R104 one2one outputs, complete development failure inventory')
        self.manifest = {'schema':'r109-failure-atlas-coverage-v1', 'pages':self.total_pages,
                         'inventory_sha256':hashlib.sha256(json_bytes(inventory_path)).hexdigest(),
                         'notes_sha256':hashlib.sha256(json_bytes(notes_path)).hexdigest() if notes_path else None,
                         'input_json_hash_policy':'SHA-256 of uncompressed input JSON bytes; gzip packaging does not change identity.',
                         'builder_sha256':sha(__file__), 'case_pages':[], 'control_pages':[],
                         'image_sha256':{k:v['image_sha256'] for k,v in data['images'].items()},
                         'model_calls':0, 'recognition_evaluations':0, 'annotation_changes':0,
                         'raster_policy':'Unchanged source RGB samples; lossless PDF image compression; vector marks.',
                         'page_size_points':[PAGE_W,PAGE_H]}

    def start(self, title, subtitle, key, outline=None):
        self.page += 1
        self.pdf.bookmarkPage(key)
        self.pdf.addOutlineEntry(outline or title, key, level=0)
        text(self.pdf, MARGIN, PAGE_H-36, 'R109  /  ORIGINAL-PIXEL FAILURE ATLAS', 9.0, TEAL, True)
        text(self.pdf, MARGIN, PAGE_H-66, title, 17.2, INK, True)
        text(self.pdf, MARGIN, PAGE_H-86, subtitle, 10.1, MUTED)
        line(self.pdf, PAGE_H-98)

    def finish(self):
        line(self.pdf, 43)
        text(self.pdf, MARGIN, 27, 'Fixed R102 references • R104 one2one outputs • Development evidence', 8.0, MUTED)
        self.pdf.setFont('Atlas', 8.0); self.pdf.setFillColor(MUTED)
        self.pdf.drawRightString(PAGE_W-MARGIN, 27, f'{self.page} / {self.total_pages}')
        self.pdf.showPage()

    def overview(self):
        self.start('Look closely before changing the model',
                   'All current supplied-start misses and extras, with the same original pixels.', 'overview')
        y = PAGE_H-128
        y = paragraph(self.pdf,
            'This atlas preserves <b>36 failure entries</b>: <b>8 missed reference fronts</b>, '
            '<b>2 duplicate extras</b> and <b>26 other extras</b>. They come from the unchanged '
            '20-image development set with 658 R102 reference fronts and 583 complete corner pairs. '
            'Each entry has its own page; the same physical region may appear more than once when '
            'it participates in different failures.', MARGIN, y, CONTENT_W, 13, 18.5)
        y -= 28
        for x, count, label in [(MARGIN, '8', 'missed fronts'), (MARGIN+180, '2', 'duplicate extras'),
                                 (MARGIN+360, '26', 'other extras')]:
            text(self.pdf, x, y-36, count, 34, TEAL, True)
            text(self.pdf, x, y-58, label, 11.3, INK)
        y -= 98
        summaries = self.notes.get('summary', [
            'Seven missed references have an eligible saved candidate below the fixed score cutoff; one has a candidate removed by post-clip suppression.',
            'A duplicate has a second eligible output for an already matched reference. An other extra does not pass the reference matching rule; that does not by itself identify its physical surface.',
            'The generic-start model is a fixed comparison. Its different training history prevents treating a single visual difference as an isolated causal intervention.'
        ])
        for item in note_list(summaries):
            y = paragraph(self.pdf, escape(str(item)), MARGIN, y, CONTENT_W, 11.6, 16.4)
            y -= 16
        y -= 5
        text(self.pdf, MARGIN, y, 'How to read a case', 13, INK, True); y -= 22
        for title, value in [
            ('1  Locate', 'The full-frame locator shows where the unchanged crop came from.'),
            ('2  Inspect', 'Read the unannotated crop first, then the identical crop with the fixed reference and model marks.'),
            ('3  Compare', 'Check the native anchor, score, corner confidence and selection fate. A raw candidate is not a returned detection.'),
            ('4  Qualify', 'Treat brightness, colour and edge measurements as image descriptors. Material, lighting and optical causes require additional measurements.')]:
            y = paragraph(self.pdf, f'<b>{title}.</b> {escape(value)}', MARGIN, y, CONTENT_W, 11.3, 16.2); y -= 12
        if self.controls:
            y = paragraph(self.pdf, '<b>Eight paired-control pages</b> follow the complete case section. '
                          'Their matched detected partial fronts were chosen by recorded geometry and reference metadata, '
                          'without using image brightness or optical measurements.', MARGIN, y-5, CONTENT_W, 11.3, 16.2)
        paragraph(self.pdf, '<b>Scope.</b> No new model inference or training. The sensitivity study only recomputes '
                  'matching from fixed outputs; no annotation is changed. These reused development images do not '
                  'provide an independent test of generalisation.',
                  MARGIN, 131, CONTENT_W, 10.5, 14.2, max_height=70)
        self.finish()

    def legend(self):
        self.start('The marks and the limits', 'Reference facts, saved predictions and diagnostic candidates remain distinct.', 'legend')
        rows = [
            (ORANGE, 'solid', 'Reference rectangle', 'The fixed R102 front extent. The ID is the original R-number within its image.'),
            (PURPLE, 'point', 'Known reference corner', 'A filled purple circle means an annotated corner exists. Missing or unknown corners are not drawn.'),
            (BLUE, 'dash', 'Matched output or raw candidate', 'A dashed blue rectangle can be a returned matched output or a raw diagnostic candidate. Its caption states which.'),
            (RED, 'dash', 'Returned extra', 'A dashed red rectangle is a duplicate or other unmatched output retained by the fixed evaluation rule.')]
        y = PAGE_H-132
        for col, kind, name, explanation in rows:
            self.pdf.setStrokeColor(col); self.pdf.setFillColor(col); self.pdf.setLineWidth(2)
            if kind == 'point':
                self.pdf.circle(MARGIN+19, y-10, 4, fill=1, stroke=0)
            else:
                self.pdf.setDash(5, 3) if kind == 'dash' else self.pdf.setDash()
                self.pdf.rect(MARGIN+1, y-25, 38, 28, stroke=1, fill=0); self.pdf.setDash()
            y2 = paragraph(self.pdf, f'<b>{name}</b><br/>{escape(explanation)}', MARGIN+55, y+4, CONTENT_W-55, 11.7, 16.3)
            y = y2-32
        y = paragraph(self.pdf, '<b>Predicted corners.</b> Filled blue/red squares have saved point confidence '
                      'at least 0.50. Hollow crossed circles fall below 0.50. Both are model predictions; '
                      'neither creates a reference corner. The two saved confidences are printed on the case page.',
                      MARGIN, y, CONTENT_W, 12, 17); y -= 25
        y = paragraph(self.pdf, '<b>Anchor identity.</b> A9195 means native dense anchor 9195 in that model, head and image. '
                      'Anchor IDs are not renumbered by the PDF. An identically numbered anchor in the other training arm '
                      'does not mean the same learned detector state.', MARGIN, y, CONTENT_W, 12, 17); y -= 25
        y = paragraph(self.pdf, '<b>Matching.</b> A returned detection requires score strictly above 0.25. '
                      'The reference matching rule accepts box IoU at least 0.50. The additional post-clip suppression '
                      'uses mutual prediction IoU strictly above 0.50. Known-corner tests use saved point confidence '
                      'at least 0.50. IoU is intersection area divided by union area.', MARGIN, y, CONTENT_W, 12, 17); y -= 25
        y = paragraph(self.pdf, '<b>Pixels and scale.</b> All images are the original 1280 × 720 PNGs. '
                      'Crop bounds use original-image pixels: [left, top, right, bottom), with right and bottom excluded. '
                      'All case panels use the same bounds. Display enlargement adds no spatial detail. '
                      'Source samples are losslessly embedded; only diagnostic marks are added as separate vector objects.',
                      MARGIN, y, CONTENT_W, 12, 17); y -= 25
        paragraph(self.pdf, '<b>Physical interpretation.</b> A low image contrast, thin box or bright patch can suggest '
                  'a testable hypothesis. It does not determine surface reflectance, illumination, focus, depth, '
                  'polarisation or the presence of an unlabelled front. Geometric association alone is not physical ownership.',
                  MARGIN, y, CONTENT_W, 12, 17, max_height=y-62)
        self.finish()

    def index(self):
        self.start('Complete case index', 'Click a row to open its case. Every supplied-start failure is included.', 'index')
        y = PAGE_H-132
        text(self.pdf, MARGIN, y, '#', 10, MUTED, True)
        text(self.pdf, MARGIN+28, y, 'Outcome', 10, MUTED, True)
        text(self.pdf, MARGIN+124, y, 'Image / reference or anchor', 10, MUTED, True)
        self.pdf.drawRightString(PAGE_W-MARGIN, y, 'Page')
        y -= 23
        for number, case in enumerate(self.data['cases'], 1):
            if number % 2:
                self.pdf.setFillColor(PALE); self.pdf.rect(MARGIN-3, y-5, CONTENT_W+6, 18, fill=1, stroke=0)
            rid = short_ref(case['reference_id']) if case['kind']=='miss' else 'A'+str(case['primary']['anchor'])
            label = {'miss':'Miss', 'duplicate':'Duplicate', 'other':'Other extra'}[case['kind']]
            text(self.pdf, MARGIN, y, f'{number:02d}', 10.1)
            text(self.pdf, MARGIN+28, y, label, 10.1)
            text(self.pdf, MARGIN+124, y, f'{case["image"]} / {rid}', 10.1)
            self.pdf.drawRightString(PAGE_W-MARGIN, y, str(3+number))
            self.pdf.linkRect('', case['key'], (MARGIN-3,y-5,PAGE_W-MARGIN+3,y+13), relative=0, thickness=0)
            y -= 18.8
        if self.controls:
            y -= 15
            text(self.pdf, MARGIN, y, f'Paired controls: pages 40–47', 11.0, TEAL, True); y -= 22
        paragraph(self.pdf, 'Within each outcome, entries are sorted by image and the stable reference or native anchor ID. '
                  'Repeated regions retain separate entries when they have separate evaluation roles. '
                  'For an extra with zero overlap to all references, no arbitrary reference ID is assigned.',
                  MARGIN, y, CONTENT_W, 10.3, 14.3, max_height=y-65)
        self.finish()

    def case(self, number, case):
        p, ref = case['primary'], case['focus_reference']
        kind = {'miss':'Missed reference', 'duplicate':'Duplicate extra', 'other':'Other extra'}[case['kind']]
        identity = short_ref(case['reference_id']) if case['kind']=='miss' else f'A{p["anchor"]}'
        self.start(f'{number:02d}  {kind}  |  {identity}',
                   f'{case["image"]}  •  supplied cassette start  •  one2one head',
                   case['key'], f'{number:02d} {kind}: {case["image"]}/{identity}')
        image = self.images[case['image']]; crop = case['crop_xyxy']
        draw_locator(self.pdf, image, crop, MARGIN, 934)
        note = self.case_notes.get(case['key'], {})
        stage = {'eligible_geometry_below_score_cutoff':'Eligible geometry; score below cutoff',
                 'postclip_suppression':'Eligible candidate removed by post-clip suppression',
                 'retained duplicate output':'Retained duplicate output',
                 'retained other output':'Retained other unmatched output'}.get(case['stage'],case['stage'])
        stats = [f'<b>{escape(stage)}</b>',
                 f'Native anchor <b>A{p["anchor"]}</b>; score <b>{score(p["confidence"])}</b>',
                 f'Corner confidences: {p["keypoints"][0][2]:.3f}, {p["keypoints"][1][2]:.3f}',
                 'Returned output: <b>'+('yes' if p['returned'] else 'no; diagnostic candidate only')+'</b>']
        if case['related_primary']:
            q=case['related_primary'][0]
            stats.append(f'Related A{q["anchor"]}: score {score(q["confidence"])} ({q["category"]})')
        paragraph(self.pdf, '<br/>'.join(stats), MARGIN+171, 934, CONTENT_W-171, 10.1, 14.2, max_height=88)
        w,h = box_size(p['bbox_xyxy'])
        geometry = f'Output box: {w:.2f} × {h:.2f} px. '
        if ref:
            rw,rh = box_size(ref['bbox_xyxy'])
            geometry += f'Reference {short_ref(ref["id"])}: {rw:.2f} × {rh:.2f} px; {ref["known_corners"]}/2 known corners. '
            geometry += f'Box IoU: {case["primary_reference_iou"]:.4f}.'
        else:
            geometry += 'No reference overlap; no physical owner assigned.'
        paragraph(self.pdf, escape(geometry), MARGIN, 830, CONTENT_W, 10.4, 14.1, max_height=31)
        scale=min(CONTENT_W/(crop[2]-crop[0]),180/(crop[3]-crop[1]))
        caption(self.pdf, 'Original pixels', 782,
                f'[{crop[0]}, {crop[1]}, {crop[2]}, {crop[3]}) • {crop[2]-crop[0]} × {crop[3]-crop[1]} px • {scale:.2f} pt/px')
        original_meta = draw_view(self.pdf, image, crop, (MARGIN,585,CONTENT_W,180))
        caption(self.pdf, 'Fixed references + supplied-start predictions', 569,
                'orange references • blue candidates/matches • red extras')
        refs = self.data['images'][case['image']]['references']
        predictions = [p]+[q for q in case['related_primary'] if q['anchor'] != p['anchor']]
        draw_view(self.pdf, image, crop, (MARGIN,372,CONTENT_W,180), refs, predictions,
                  ref['id'] if ref else None)
        gen = case.get('generic')
        generic_label = f'A{gen["anchor"]} • score {score(gen["confidence"])} • '+('returned '+gen['category'] if gen['returned'] else 'raw; not returned') if gen else 'no positive-overlap returned comparison'
        caption(self.pdf, 'Fixed generic-start comparison', 356, generic_label)
        draw_view(self.pdf, image, crop, (MARGIN,247,CONTENT_W,92), refs, [gen] if gen else [],
                  ref['id'] if ref else None, draw_points=True)
        y = 230
        if gen:
            y = paragraph(self.pdf, f'Generic corner confidences: {gen["keypoints"][0][2]:.3f}, {gen["keypoints"][1][2]:.3f}. '
                          + ('Same fixed reference; separate trained state.' if ref else 'Comparison is geometric proximity, not assigned physical ownership.'),
                          MARGIN,y,CONTENT_W,9.3,12.2); y-=8
        parts=[]
        for key,label in [('observation','Pixel review'),('geometry','Geometry'),('optical','Image descriptors'),('hypothesis','Interpretation')]:
            for item in note_list(note.get(key)):
                parts.append(f'<b>{label}.</b> {escape(str(item))}')
        for item in note_list(note.get('metric_lines')):
            parts.append(escape(str(item)))
        if not parts:
            parts=[f'<b>Geometry.</b> Image boundary: {escape(border_text(ref["bbox_xyxy"] if ref else p["bbox_xyxy"]))}. '
                   + ('Unknown reference corners remain unknown.' if ref and ref['known_corners']<2 else 'Reference identity and output identity remain separate.'),
                   '<b>Interpretation.</b> These saved image and output measurements do not establish a material or lighting cause.']
        value='<br/>'.join(parts)
        paragraph(self.pdf,value,MARGIN,y,CONTENT_W,10.15,13.35,max_height=y-57)
        self.manifest['case_pages'].append({'key':case['key'],'number':number,'page':self.page,'kind':case['kind'],
                    'reference_id':case['reference_id'],'primary_anchor':p['anchor'],'primary_returned':p['returned'],
                    'shown_primary_anchors':[q['anchor'] for q in predictions],
                    'generic_anchor':gen['anchor'] if gen else None,
                    'known_reference_corners':ref['known_corners'] if ref else None,**original_meta})
        self.finish()

    def control(self, pair_number, case_number, case, control):
        rid = control['reference_id']
        image_id = rid.split('/')[0]
        ref = {'id':rid,'bbox_xyxy':control['bbox_xyxy'],'keypoints':control['keypoints'],
               'known_corners':sum(p[2]>0 for p in control['keypoints'])}
        pred = {**control['prediction'],'returned':True,'category':'matched'}
        ctrl_crop = control.get('crop_xyxy') or crop_for([ref['bbox_xyxy'],pred['bbox_xyxy']])
        self.start(f'Control pair {pair_number:02d}  |  case {case_number:02d}',
                   f'Missed {case["reference_id"]}  •  detected {rid}', 'control_'+case['key'])
        width=(CONTENT_W-18)/2
        left,right=MARGIN,MARGIN+width+18
        text(self.pdf,left,929,'MISSED PARTIAL FRONT',11,RED,True)
        text(self.pdf,right,929,'DETECTED PARTIAL CONTROL',11,TEAL,True)
        for x, image_name, crop, r, ps in [
            (left,case['image'],case['crop_xyxy'],case['focus_reference'],[case['primary']]+case['related_primary']),
            (right,image_id,ctrl_crop,ref,[pred])]:
            image=self.images[image_name]
            text(self.pdf,x,907,'Original pixels',10.5,INK,True)
            draw_view(self.pdf,image,crop,(x,694,width,198))
            text(self.pdf,x,676,'Fixed reference + saved prediction',10.0,INK,True)
            draw_view(self.pdf,image,crop,(x,463,width,198),
                      self.data['images'][image_name]['references'],ps,r['id'])
            rw,rh=box_size(r['bbox_xyxy'])
            paragraph(self.pdf,f'<b>{escape(r["id"])}</b><br/>{rw:.2f} × {rh:.2f} native px; {r["known_corners"]}/2 known corners<br/>'
                      f'Crop [{crop[0]}, {crop[1]}, {crop[2]}, {crop[3]})<br/>'
                      f'Boundary: {escape(border_text(r["bbox_xyxy"]))}',x,444,width,10.5,15.3,max_height=98)
        y=326
        y=paragraph(self.pdf,f'<b>Detected control output:</b> A{pred["anchor"]}; score {score(pred["confidence"])}; '
                    f'corner confidences {pred["keypoints"][0][2]:.3f}, {pred["keypoints"][1][2]:.3f}. '
                    'Panel display scales may differ; compare native pixel dimensions.',MARGIN,y,CONTENT_W,11.0,15.0);y-=15
        for item in note_list(control.get('comparison_lines')):
            y=paragraph(self.pdf,escape(str(item)),MARGIN,y,CONTENT_W,10.6,14.5,max_height=y-118);y-=9
        paragraph(self.pdf,'<b>Control limitation.</b> This is a deterministic, geometry-based descriptive comparison. '
                  'It does not isolate an optical mechanism, remove confounding or estimate a population effect.',
                  MARGIN,110,CONTENT_W,10.5,14.3,max_height=52)
        self.manifest['control_pages'].append({'case_key':case['key'],'page':self.page,'reference_id':rid,
                    'prediction_anchor':pred['anchor'],'crop_xyxy':ctrl_crop})
        self.finish()

    def methods(self):
        self.start('Methods and interpretation', 'Saved records, native coordinates and explicit limits.', 'methods')
        sections=[
            ('Fixed evidence', 'The complete one2one supplied-start failure inventory comes from the retained R104 output, '
             'the R105 stage and extra ledgers, and the R102 reference labels. Every one of the 1,353 retained outputs '
             'across both starts was exactly checked against its saved native dense anchor after the original coordinate mapping.'),
            ('Native coordinate mapping', 'The saved one2one dense records are float32. The 8-pixel vertical letterbox offset '
             'is subtracted from box and corner y-coordinates. Coordinates are clipped to the original 1280 × 720 extent. '
             'No new model forward pass, backward pass, optimizer step or output threshold is used. '
             'The separate sensitivity study recomputes matching from fixed outputs only.'),
            ('Crop selection', 'Each case crop is determined from the union of its reference, primary saved prediction, '
             'related supplied prediction and fixed generic comparison. The union is expanded to at least 170 pixels wide '
             'and 100 pixels high, otherwise by factors 1.5 and 1.8, then clipped to the image. Border crops can consequently '
             'be smaller. The unannotated and annotated case panels use exactly the same crop coordinates.'),
            ('Reference association', 'Misses retain their actual R102 reference identity. Duplicate extras use the recorded '
             'duplicate owner. Other extras show the maximum-overlap reference only when overlap is positive. '
             'Zero-overlap outputs receive no invented reference identity. This association does not establish what physical '
             'surface generated an unmatched box.'),
            ('Generic comparison', 'For a reference-associated case, the generic panel uses its matched output if detected, '
             'otherwise the saved highest-score eligible candidate. For zero-reference-overlap extras, any generic '
             'comparison is the positive-overlap final box with highest mutual IoU. Different learned states are a '
             'descriptive comparison, not an isolated intervention.')]
        additional=self.notes.get('methods',[])
        if isinstance(additional,dict):
            additional=[f'{k}: {v}' for k,v in additional.items()]
        y=PAGE_H-129
        for heading,body in sections:
            y=paragraph(self.pdf,f'<b>{heading}.</b> {escape(body)}',MARGIN,y,CONTENT_W,10.8,15.1);y-=17
        for body in note_list(additional):
            y=paragraph(self.pdf,escape(str(body)),MARGIN,y,CONTENT_W,10.5,14.5,max_height=y-61);y-=12
        if self.notes.get('review_scope'):
            y=paragraph(self.pdf,'<b>Visual review.</b> '+escape(self.notes['review_scope']),
                        MARGIN,y,CONTENT_W,10.3,14.2,max_height=y-61);y-=12
        if not additional:
            paragraph(self.pdf,'<b>Optical limits.</b> Encoded-image brightness, saturation and local gradients are '
                      'descriptive image features. They are not calibrated radiance, reflectance, modulation-transfer '
                      'measurements or physical focus estimates. A single uncalibrated frame cannot independently identify '
                      'illumination, material, geometry and camera processing.',MARGIN,y,CONTENT_W,10.8,15.1,max_height=y-61)
        self.finish()

    def sources(self):
        self.start('Sources and reproducibility', 'Exact inputs, full coverage and sources for interpretation.', 'sources')
        y=PAGE_H-129
        y=paragraph(self.pdf,'<b>Repository record.</b> Siuuuers/dl; source parent '
                    '<font face="Atlas">104d840d9e4226427e66b4c0a22fa64d915df1c9</font>. '
                    'The machine-readable coverage manifest binds every case, image, control and source crop to this PDF. '
                    'All 36 case keys must occur exactly once.',MARGIN,y,CONTENT_W,11.0,15.5);y-=18
        hashes={'Normalized case inventory':self.manifest['inventory_sha256'],
                'Case notes and measurements':self.manifest['notes_sha256'],
                **self.data['source_sha256']}
        for name,digest in hashes.items():
            if not digest:continue
            text(self.pdf,MARGIN,y,name,9.5,INK,True);y-=15
            text(self.pdf,MARGIN,y,digest,7.7,MUTED);y-=23
        y-=3
        text(self.pdf,MARGIN,y,'Research sources',12,INK,True);y-=22
        research=self.notes.get('sources',[])
        if research:
            for source in research:
                if isinstance(source,str):label=source;url=None
                else:label=source.get('label') or source.get('title');url=source.get('url')
                body=escape(str(label))
                if url:body+=f'<br/><link href="{escape(url)}" color="#0066b8">{escape(url)}</link>'
                y=paragraph(self.pdf,body,MARGIN,y,CONTENT_W,10.0,14.0,max_height=y-62);y-=12
        else:
            paragraph(self.pdf,'The accompanying research note contains the source review and the full measurement '
                      'definitions. This atlas preserves the pixel evidence and the fixed evaluation identities.',
                      MARGIN,y,CONTENT_W,10.5,14.5,max_height=y-62)
        self.finish()

    def build(self):
        self.overview();self.legend();self.index()
        for number,case in enumerate(self.data['cases'],1):
            self.case(number,case)
        for pair_number,(case_number,case,control) in enumerate(self.controls,1):
            self.control(pair_number,case_number,case,control)
        self.methods();self.sources()
        assert self.page==self.total_pages
        assert len(self.manifest['case_pages'])==36
        assert len({x['key'] for x in self.manifest['case_pages']})==36
        self.pdf.save()
        self.manifest['pdf_sha256']=sha(self.output)
        self.manifest['pdf_bytes']=self.output.stat().st_size
        return self.manifest


def contact_sheets(data, images, directory):
    """Six-case review sheets; nearest-neighbour enlargement adds no new detail."""
    directory.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    paths=[]
    for start in range(0,36,6):
        sheet=Image.new('RGB',(1280,1050),'#f7f7f4');draw=ImageDraw.Draw(sheet)
        for k,case in enumerate(data['cases'][start:start+6]):
            x=(k%2)*640;y=(k//2)*350
            crop=images[case['image']].crop(case['crop_xyxy']);native=crop.size
            factor=min(610/native[0],280/native[1]);size=(round(native[0]*factor),round(native[1]*factor))
            crop=crop.resize(size,Image.Resampling.NEAREST)
            sheet.paste(crop,(x+(640-size[0])//2,y+56+(280-size[1])//2))
            draw.text((x+12,y+8),f'{start+k+1:02d} {case["kind"]} {case["key"]}',font=font,fill='#222222')
            draw.text((x+12,y+31),f'Native {native[0]} × {native[1]} px | bounds {case["crop_xyxy"]}',font=font,fill='#555555')
        path=directory/f'contact_{start//6+1:02d}.png';sheet.save(path);paths.append(str(path))
    return paths


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases',type=Path,required=True,help='Normalized case inventory, JSON or lossless JSON.gz.')
    ap.add_argument('--images',type=Path,required=True)
    ap.add_argument('--notes',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--contact-sheets',type=Path)
    args=ap.parse_args()
    data=read_json(args.cases);notes=read_json(args.notes) if args.notes else {}
    assert len(data['cases'])==36
    assert {kind:sum(c['kind']==kind for c in data['cases']) for kind in ('miss','duplicate','other')}=={'miss':8,'duplicate':2,'other':26}
    images={}
    for name,meta in data['images'].items():
        path=args.images/meta['image_file']
        if sha(path)!=meta['image_sha256']:
            raise ValueError(f'Original encoded image hash mismatch: {path}')
        with Image.open(path) as image:
            assert image.size==(1280,720)
            images[name]=image.convert('RGB')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    register_fonts()
    atlas=Atlas(data,images,notes,args.output,args.cases,args.notes)
    manifest=atlas.build()
    if args.contact_sheets:
        manifest['contact_sheets']=contact_sheets(data,images,args.contact_sheets)
    manifest_path=args.manifest or args.output.with_suffix('.coverage.json')
    manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'pdf':str(args.output),'coverage':str(manifest_path),'pages':manifest['pages'],
                      'cases':len(manifest['case_pages']),'controls':len(manifest['control_pages']),
                      'bytes':manifest['pdf_bytes'],'sha256':manifest['pdf_sha256']}))


if __name__=='__main__':
    main()
