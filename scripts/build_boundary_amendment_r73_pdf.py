#!/usr/bin/env python3
"""Build the one-photograph R73 boundary amendment sheet.

The source photograph is displayed directly with separate vector overlays.
This script reads an independent physical-review record and never edits labels.
Render the resulting single page and inspect it before recording visual approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


REPO = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = landscape(A4)
MARGIN = 32.0
INK = colors.HexColor('#203344')
MUTED = colors.HexColor('#566674')
LINE = colors.HexColor('#CAD3DA')
OLD = colors.HexColor('#C92D60')
NEW = colors.HexColor('#16824F')
BLUE = colors.HexColor('#087FE0')
FOCUS = colors.HexColor('#F1A33A')


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fonts(directory: Path | None) -> tuple[str, str]:
    """Use an embedded system font when available, with a portable fallback."""
    candidates = [directory] if directory else []
    candidates.extend([
        Path('/usr/share/fonts/truetype/dejavu'),
        Path('/usr/share/fonts/dejavu'),
    ])
    for candidate in candidates:
        regular = candidate / 'DejaVuSans.ttf'
        bold = candidate / 'DejaVuSans-Bold.ttf'
        if regular.is_file() and bold.is_file():
            pdfmetrics.registerFont(TTFont('BoundarySans', str(regular)))
            pdfmetrics.registerFont(TTFont('BoundarySans-Bold', str(bold)))
            return 'BoundarySans', 'BoundarySans-Bold'
    return 'Helvetica', 'Helvetica-Bold'


def build(image_path: Path, review_path: Path, reference_root: Path,
          output_path: Path, receipt_path: Path | None,
          font_dir: Path | None) -> dict:
    review = json.loads(review_path.read_text())
    assert review['status'] == 'adopted'
    assert review['image']['sha256'] == sha256(image_path), 'Wrong source photograph'
    assert review['image']['name'] == 'new_000090.png'
    image = Image.open(image_path).convert('RGB')
    assert list(image.size) == review['image']['dimensions'] == [1280, 720]
    before = review['decision']['bbox_before_xyxy']
    after = review['decision']['bbox_after_xyxy']
    assert before == [569, 449, 620, 470]
    assert after == [569, 449, 615, 470]
    corners = review['decision']['keypoints_xyv']
    assert corners[0][2] == 2 and corners[1] == [0, 0, 0]
    crop = review['display']['detail_crop_xyxy']
    assert crop == [560, 438, 632, 480]
    reference = review['reference_verification']
    manifest_path = reference_root / 'manifest.json'
    amendment_path = reference_root / 'amendment.json'
    labels_path = reference_root / 'labels/new_000090.txt'
    assert sha256(manifest_path) == reference['manifest']['sha256']
    assert sha256(amendment_path) == reference['amendment']['sha256']
    assert sha256(labels_path) == reference['revised_label']['sha256']
    assert labels_path.read_text().splitlines()[38] == reference['revised_label']['row']
    amendment = json.loads(amendment_path.read_text())
    assert amendment['before_box_xyxy'] == before
    assert amendment['after_box_xyxy'] == after
    assert amendment['changed_keypoint_slots'] == []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    regular, bold = fonts(font_dir)
    pdf = canvas.Canvas(str(output_path), pagesize=(WIDTH, HEIGHT),
                        pageCompression=1, invariant=1)
    pdf.setTitle('Cassette front boundary amendment')
    pdf.setAuthor('Cassette vision project')
    pdf.setSubject('One photographed front with its revised visible right extent')
    pdf.setCreator(Path(__file__).name)

    def text(value, x, y, size=10, color=INK, weight=False):
        pdf.setFillColor(color)
        pdf.setFont(bold if weight else regular, size)
        pdf.drawString(x, y, value)

    def paragraph(value, x, top, width, size=10, leading=None, color=INK):
        style = ParagraphStyle('body', fontName=regular, fontSize=size,
                               leading=leading or size * 1.4,
                               textColor=color)
        para = Paragraph(value, style)
        _, height = para.wrap(width, HEIGHT)
        para.drawOn(pdf, x, top - height)
        return height

    def picture(bounds, x, y, width, height):
        pixels = image.crop(tuple(bounds))
        scale = min(width / pixels.width, height / pixels.height)
        dw, dh = pixels.width * scale, pixels.height * scale
        dx, dy = x + (width - dw) / 2, y + (height - dh) / 2
        pdf.drawImage(ImageReader(pixels), dx, dy, dw, dh)
        pdf.setStrokeColor(LINE)
        pdf.setLineWidth(0.5)
        pdf.rect(dx, dy, dw, dh, stroke=1, fill=0)

        def point(px, py):
            return dx + (px - bounds[0]) * scale, dy + dh - (py - bounds[1]) * scale
        return point

    def rectangle(bounds, transform, color, width=1.15, dash=None):
        left, top = transform(bounds[0], bounds[1])
        right, bottom = transform(bounds[2], bounds[3])
        pdf.setStrokeColor(color)
        pdf.setLineWidth(width)
        pdf.setDash(dash or [])
        pdf.rect(left, bottom, right - left, top - bottom, stroke=1, fill=0)
        pdf.setDash([])

    def observed_point(transform, color):
        x, y = transform(*corners[0][:2])
        pdf.setFillColor(colors.white)
        pdf.setStrokeColor(color)
        pdf.setLineWidth(1.0)
        pdf.circle(x, y, 2.2, stroke=1, fill=1)

    text('Cassette front boundary amendment', MARGIN, HEIGHT - 35, 20, weight=True)
    text('new_000090 / R039  |  Right box edge: 620 to 615 pixels',
         MARGIN, HEIGHT - 57, 11.2, MUTED)

    text('Original photograph', MARGIN, HEIGHT - 84, 10.7, weight=True)
    full_point = picture([0, 0, 1280, 720], MARGIN, HEIGHT - 275, 320, 180)
    rectangle(crop, full_point, FOCUS, width=1.5)
    text('Outlined region enlarged below', MARGIN, HEIGHT - 289, 8.4, MUTED)

    right_x = MARGIN + 343
    right_width = WIDTH - MARGIN - right_x
    top = HEIGHT - 84
    top -= paragraph('<b>Keep the furthest visible frontal material.</b>',
                     right_x, top, right_width, 11.6, 16.2) + 8
    top -= paragraph('The upper/rightmost part of this front remains visible beyond '
                     'the blue alternative. Its enclosing box can contain some '
                     'gripper pixels beside the sloping occlusion boundary.',
                     right_x, top, right_width, 10.4, 14.6) + 12
    for label, value, color in [
            ('Previous box', '[569, 449, 620, 470]', OLD),
            ('Revised box', '[569, 449, 615, 470]', NEW),
            ('Lower corners', 'Left observed. Right unavailable.', INK)]:
        text(label, right_x, top, 9.6, color, weight=True)
        text(value, right_x + 94, top, 9.6, INK)
        top -= 19
    paragraph('The box coordinates are [left, top, right, bottom] in original-image pixels.',
              right_x, top + 2, right_width, 8.6, 11.5, MUTED)

    gap = 14.0
    panel_width = (WIDTH - 2 * MARGIN - 2 * gap) / 3
    panel_top = 282.0
    panel_height = panel_width * (crop[3] - crop[1]) / (crop[2] - crop[0])
    panel_bottom = panel_top - panel_height
    panels = [
        ('Unmarked pixels', 'Original material and occlusion', None),
        ('Previous boundary', 'Magenta box: right edge 620', before),
        ('Adopted boundary', 'Green box: right edge 615', after),
    ]
    for index, (heading, caption, bounds) in enumerate(panels):
        x = MARGIN + index * (panel_width + gap)
        text(heading, x, panel_top + 14, 10.6, weight=True)
        transform = picture(crop, x, panel_bottom, panel_width, panel_height)
        if bounds is not None:
            rectangle(bounds, transform, OLD if index == 1 else NEW)
            observed_point(transform, OLD if index == 1 else NEW)
        if index == 2:
            blue_x = review['screenshot_mapping']['blue']['comparison_nominal_x']
            x0, y0 = transform(blue_x, after[1])
            x1, y1 = transform(blue_x, after[3])
            pdf.setStrokeColor(BLUE)
            pdf.setLineWidth(0.85)
            pdf.setDash([3, 2])
            pdf.line(x0, y0, x1, y1)
            pdf.setDash([])
        text(caption, x, panel_bottom - 15, 8.8, MUTED)
        if index == 2:
            text('Blue alternative: x = 611', x, panel_bottom - 28, 8.8, BLUE)

    paragraph('<b>One boundary changed.</b> The circle marks the existing observed left corner. '
              'The hidden right corner stays unavailable.',
              MARGIN, 91, WIDTH - 2 * MARGIN, 9.5, 13.3)
    paragraph('The soft edge supports a nominal right bound of 615 pixels, with a visual '
              'ambiguity of about 613-617. Enlarging this view adds no new image detail.',
              MARGIN, 66, WIDTH - 2 * MARGIN, 9.0, 12.6, MUTED)
    pdf.setStrokeColor(LINE)
    pdf.setLineWidth(0.5)
    pdf.line(MARGIN, 31, WIDTH - MARGIN, 31)
    text('Changed photograph only  |  Visible front and its own rim  |  No hidden corner inferred',
         MARGIN, 18, 7.8, MUTED)
    pdf.save()

    reader = PdfReader(str(output_path))
    assert len(reader.pages) == 1
    extracted = reader.pages[0].extract_text()
    for required in ['new_000090 / R039', '620 to 615 pixels',
                     '[569, 449, 620, 470]', '[569, 449, 615, 470]',
                     'Right unavailable.', 'Blue alternative: x = 611']:
        assert required in extracted, required
    assert ';' not in extracted
    receipt = {
        'schema': 'cassette-boundary-r73-pdf-build-v1',
        'status': 'built',
        'builder': {'path': str(Path(__file__).resolve()),
                    'sha256': sha256(Path(__file__))},
        'review': {'path': str(review_path.resolve()), 'sha256': sha256(review_path)},
        'reference': {
            'manifest': {'path': str(manifest_path.resolve()), 'sha256': sha256(manifest_path)},
            'amendment': {'path': str(amendment_path.resolve()), 'sha256': sha256(amendment_path)},
            'labels': {'path': str(labels_path.resolve()), 'sha256': sha256(labels_path)},
        },
        'image': {'path': str(image_path.resolve()), 'sha256': sha256(image_path)},
        'pdf': {'path': str(output_path.resolve()), 'sha256': sha256(output_path),
                'bytes': output_path.stat().st_size, 'pages': 1},
        'bounds': {'previous': before, 'adopted': after},
        'display_crop_xyxy': crop,
        'display_only': True,
        'annotations_modified_by_builder': False,
        'inference_results_included': False,
        'visual_review': {'completed': False, 'required': 'Render and inspect the final page PNG'},
    }
    if receipt_path:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True,
                        help='Original new_000090.png with the reviewed SHA256')
    parser.add_argument('--review', type=Path,
                        default=REPO / 'docs/thesis/evidence/boundary-context-r73/independent-physical-review.json')
    parser.add_argument('--reference-root', type=Path,
                        default=REPO / 'data/reviews/fronts-2026-11-29-r73')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output PDF path, outside the versioned repository')
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--font-dir', type=Path)
    args = parser.parse_args()
    receipt = build(args.image, args.review, args.reference_root, args.output,
                    args.receipt, args.font_dir)
    print(json.dumps(receipt['pdf'], indent=2))


if __name__ == '__main__':
    main()
