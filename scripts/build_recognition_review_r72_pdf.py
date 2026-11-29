#!/usr/bin/env python3
"""Build a photographic missed/unmatched case report from verified R72 records.

Images are displayed directly from their source pixels. Boxes and point markers
are separate vector overlays. This script never changes labels or predictions.
Render and inspect every final PDF page before completing visual_review.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from PIL import Image
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


W, H = landscape(A4)
M = 34
CW = W - 2 * M
NAVY = colors.HexColor('#18314B')
INK = colors.HexColor('#24364A')
MUTED = colors.HexColor('#586C7D')
LIGHT = colors.HexColor('#EFF4F7')
LINE = colors.HexColor('#D2DEE7')
TEAL = colors.HexColor('#007C83')
RED = colors.HexColor('#D22D4D')
ORANGE = colors.HexColor('#B86400')
PURPLE = colors.HexColor('#8254B7')
REF = colors.HexColor('#3C9AB9')
STAGE = {'confidence_gate': 'Confidence gate',
         'no_iou_eligible_decoded_box': 'Box geometry', 'native_nms': 'Suppression'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    b = Path(path).read_bytes()
    return json.loads(gzip.decompress(b) if str(path).endswith('.gz') else b)


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def score(x):
    return '-' if x is None else f'{x:.6f}' if x < .01 else f'{x:.4f}'


def candidate_score(case):
    p = case['original_stage_evidence']['highest_score_eligible_candidate']
    return p['prediction']['confidence'] if p else None


def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0., a[2] - a[0]) * max(0., a[3] - a[1]) + max(0., b[2] - b[0]) * max(0., b[3] - b[1]) - inter
    return inter / union if union else 0.


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


class Report:
    def __init__(self, data, output, images=None):
        self.data = data
        self.output = output
        self.images = images
        self.c = canvas.Canvas(str(output), pagesize=(W, H), pageCompression=1)
        self.c.setTitle('Cassette recognition: missed and unmatched cases')
        self.c.setAuthor('Cassette vision project')
        self.c.setSubject('Verified current full-image model outputs, reviewed reference and focused photographic cases')
        self.c.setCreator('build_recognition_review_r72_pdf.py')
        self.pages = []
        self.shown_predictions = set()
        self.shown_misses = set()
        self.focus_by_panel = {}
        self.style = ParagraphStyle('body', fontName='ReviewSans', fontSize=10, leading=14, textColor=INK)
        self.small = ParagraphStyle('small', parent=self.style, fontSize=8.4, leading=11.4)

    def paragraph(self, text, x, top, width, size=10, leading=None, color=INK):
        st = ParagraphStyle('local', parent=self.style, fontSize=size, leading=leading or size*1.35, textColor=color)
        p = Paragraph(text, st)
        _, height = p.wrap(width, H)
        p.drawOn(self.c, x, top-height)
        return height

    def line(self, text, x, y, size=10, bold=False, color=INK):
        self.c.setFont('ReviewSans-Bold' if bold else 'ReviewSans', size)
        self.c.setFillColor(color)
        self.c.drawString(x, y, str(text))

    def page(self, title, eyebrow, subtitle=''):
        if self.pages:
            self.c.showPage()
        self.pages.append({'page': len(self.pages)+1, 'title': title, 'eyebrow': eyebrow})
        bookmark=f'page{len(self.pages)}'
        self.c.bookmarkPage(bookmark)
        self.c.addOutlineEntry(title,bookmark,level=0,closed=False)
        self.c.setFillColor(NAVY)
        self.c.rect(0, H-72, W, 72, fill=1, stroke=0)
        self.line(eyebrow.upper(), M, H-23, 8.4, True, colors.HexColor('#93CFD0'))
        self.line(title, M, H-49, 19, True, colors.white)
        if subtitle:
            self.line(subtitle, M, H-89, 9, False, MUTED)
        self.c.setStrokeColor(LINE)
        self.c.line(M, 28, W-M, 28)
        self.line('Cassette vision | Reviewed-label checkpoint | Existing development photographs', M, 15, 7.4, color=MUTED)
        self.c.setFont('ReviewSans', 7.4)
        self.c.drawRightString(W-M, 15, f'{len(self.pages):02d}')

    def picture(self, image, box, frame, overlay=None):
        """Display native pixels and return the coordinate transform for overlays."""
        x, y, width, height = frame
        crop = image.crop(tuple(box))
        scale = min(width/crop.width, height/crop.height)
        dw, dh = crop.width*scale, crop.height*scale
        dx, dy = x+(width-dw)/2, y+(height-dh)/2
        self.c.setFillColor(LIGHT)
        self.c.roundRect(x, y, width, height, 4, fill=1, stroke=0)
        self.c.drawImage(ImageReader(crop), dx, dy, dw, dh, mask='auto')
        self.c.setStrokeColor(LINE)
        self.c.setLineWidth(.5)
        self.c.rect(dx, dy, dw, dh, fill=0, stroke=1)
        def point(px, py):
            return dx+(px-box[0])*scale, dy+dh-(py-box[1])*scale
        if overlay:
            self.c.saveState()
            p = self.c.beginPath()
            p.rect(dx, dy, dw, dh)
            self.c.clipPath(p, stroke=0, fill=0)
            overlay(point, scale, (dx, dy, dw, dh))
            self.c.restoreState()
        return point

    def box(self, bbox, point, color, width=1, dash=None):
        x0, yt = point(bbox[0], bbox[1]); x1, yb = point(bbox[2], bbox[3])
        self.c.setStrokeColor(color); self.c.setLineWidth(width)
        self.c.setDash(dash or [])
        self.c.rect(x0, yb, x1-x0, yt-yb, fill=0, stroke=1)
        self.c.setDash([])

    def marker(self, kp, point, color, cross=False):
        x, y = point(kp[0], kp[1])
        self.c.setStrokeColor(color); self.c.setFillColor(colors.white); self.c.setLineWidth(1.2)
        if cross:
            self.c.line(x-2.8, y-2.8, x+2.8, y+2.8)
            self.c.line(x-2.8, y+2.8, x+2.8, y-2.8)
        else:
            self.c.circle(x, y, 2.7, fill=1, stroke=1)

    def label(self, text, bbox, point, color, bounds, used, prefer_below=False):
        x0, yt = point(bbox[0], bbox[1]); x1, yb = point(bbox[2], bbox[3])
        bx, by, bw, bh = bounds
        fs, hh = 7.4, 11
        ww = pdfmetrics.stringWidth(text, 'ReviewSans-Bold', fs)+6
        top_options = [yb-12, yt+1, yt-12] if prefer_below else [yt+1, yb-12, yt-12]
        candidates = [(max(bx, min(xx, bx+bw-ww)), max(by, min(yy, by+bh-hh)))
                      for yy in top_options for xx in (x0, x1-ww, x0+12)]
        def collisions(c):
            x, y = c
            return sum(max(0, min(x+ww, a+w)-max(x, a))*max(0, min(y+hh, b+h)-max(y, b)) for a,b,w,h in used)
        tx, ty = min(candidates, key=collisions)
        used.append((tx, ty, ww, hh))
        self.c.setFillColor(colors.white); self.c.setStrokeColor(color); self.c.setLineWidth(.35)
        self.c.roundRect(tx, ty, ww, hh, 1.5, fill=1, stroke=1)
        self.line(text, tx+3, ty+2.4, fs, True, color)

    def image(self, stem):
        entry = self.data['images'][stem]
        path = Path(self.images)/f'{stem}.png' if self.images else Path(entry['image_path'])
        if sha(path) != entry['sha256']:
            raise RuntimeError(f'Photograph hash differs: {stem}')
        im = Image.open(path).convert('RGB')
        if im.size != (1280,720):
            raise RuntimeError('Unexpected image dimensions')
        return im

    def table(self, rows, widths, x, top, font=9, row_height=None, padding=6):
        styled = [[Paragraph(esc(v), ParagraphStyle('cell', parent=self.small,
                  fontName='ReviewSans-Bold' if i==0 else 'ReviewSans',
                  fontSize=font, leading=font*1.25,
                  textColor=colors.white if i==0 else INK)) for v in row] for i,row in enumerate(rows)]
        t = Table(styled, colWidths=widths, rowHeights=row_height)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),
                 ('VALIGN',(0,0),(-1,-1),'TOP'), ('LEFTPADDING',(0,0),(-1,-1),7),
                 ('RIGHTPADDING',(0,0),(-1,-1),7), ('TOPPADDING',(0,0),(-1,-1),padding),
                 ('BOTTOMPADDING',(0,0),(-1,-1),padding), ('LINEBELOW',(0,0),(-1,0),.5,NAVY),
                 ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),
                 ('LINEBELOW',(0,-1),(-1,-1),.5,LINE)]))
        _, height = t.wrap(sum(widths), H)
        t.drawOn(self.c, x, top-height)
        return height

    def legend(self, x, top, width, compact=False):
        entries=[(RED,'Missed reference',False),(REF,'Other reference',False),
                 (ORANGE,'Unmatched output',True),(PURPLE,'Duplicate subset',True)]
        size=8 if compact else 9
        for idx,(col,txt,dash) in enumerate(entries):
            xx=x+(idx%2)*(width/2); yy=top-(idx//2)*17
            self.c.setStrokeColor(col); self.c.setLineWidth(1.2); self.c.setDash([3,2] if dash else [])
            self.c.rect(xx,yy-2,13,8,fill=0,stroke=1); self.c.setDash([])
            self.line(txt,xx+19,yy-1,size,color=INK)
        self.paragraph('Circles: known annotation corners. Crosses: accepted predicted corners. '
                       'Only available or accepted points are drawn.', x, top-32, width, 7.8)

    def cover(self):
        self.page('Missed and unmatched recognition', 'Visual case report | 28 November 2026',
                  'Current full-image two-view baseline, evaluated against the 658-front reviewed reference')
        metrics=[('18','missed fronts'),('50','unmatched outputs'),('14','duplicates within the 50'),('572 / 583','complete pairs within 5 px')]
        gap=12; width=(CW-3*gap)/4
        for i,(value,label) in enumerate(metrics):
            xx=M+i*(width+gap)
            self.c.setFillColor(LIGHT); self.c.roundRect(xx,H-170,width,57,5,fill=1,stroke=0)
            self.line(value,xx+12,H-139,23,True,NAVY)
            self.line(label,xx+12,H-157,8.7,color=MUTED)
        self.line('Where the misses arise',M,H-201,13,True)
        self.paragraph('All 18 missed fronts have incomplete corner annotations: 13 have one known lower corner '
                       'and five have none. The model detects all 583 fronts with both corners known. '
                       'The original-view candidate trace explains the 18 misses as follows.',M,H-215,370,10)
        rows=[['Stage','Misses','What the record establishes'],
              ['Confidence gate','12','A sufficiently overlapping candidate exists, but none passes score > 0.25.'],
              ['Box geometry','5','No decoded candidate reaches the fixed matching IoU of 0.50.'],
              ['Suppression','1','A higher-scoring box removes every eligible above-threshold candidate.']]
        self.table(rows,[104,51,215],M,H-287,font=8.7)
        xx=M+402
        self.line('How to read the cases',xx,H-201,13,True)
        self.paragraph('<b>Missed front</b>: an annotation has no matched final prediction. '
                       '<b>Unmatched output</b>: a prediction has no assigned annotation. '
                       '<b>Duplicate</b>: an unmatched prediction overlaps an already matched annotation by IoU >= 0.50.',
                       xx,H-215,CW-402,10)
        self.paragraph('An unmatched output can overlap visible cassette material. Its evaluation category alone does not '
                       'determine whether that material belongs to a separate front. IoU measures shared box area divided '
                       'by combined area. It is 1 for identical boxes and 0 for no overlap.',
                       xx,H-310,CW-402,10)
        self.legend(xx,H-386,CW-402)
        self.paragraph('<b>Scope.</b> Eleven photographic case pages cover every missed front and the main unmatched clusters. '
                       'The final indexes list all 18 misses and all 50 unmatched outputs. Crops in this PDF are enlarged displays '
                       'of the existing pixels. The annotation review is complete and this report makes no label amendments. '
                       'Best eligible score and best decoded IoU can refer to different candidates.',
                       M,99,CW,9.2)

    def selected_outputs(self, panel):
        image=self.data['images'][panel['image']]
        byid={x['prediction_id']:x for x in image['predictions']}
        extras=[x for x in self.data['unmatched_ranked_by_confidence']
                if x['prediction_id'] in panel['contained_extra_ids']]
        if panel['id']=='suppression_case':
            ids=['baseline/new_000090/P048']
            return [byid[i] for i in ids]
        if panel['id']=='double_duplicate':
            extras=[x for x in extras if x['status']=='duplicate' and
                    any(z['reference_id'].endswith('/R018') for z in x.get('duplicate_competitions',[]))]
            matched=[]
            for x in extras:
                for z in x.get('duplicate_competitions',[]):
                    mid=f"baseline/{panel['image']}/P{z['matched_prediction_index']+1:03d}"
                    if mid in byid and mid not in [a['prediction_id'] for a in matched]:matched.append(byid[mid])
            return matched+extras
        return extras[:3]

    def panel(self, panel, number):
        stem=panel['image']; im=self.image(stem); image=self.data['images'][stem]
        selected=self.selected_outputs(panel)
        self.focus_by_panel[panel['id']]=[x['prediction_id'] for x in selected]
        for r in selected:self.shown_predictions.add(r['prediction_id'])
        self.shown_misses.update(panel['selected_misses'])
        self.page(panel['title'],f'Case {number:02d} of 11 | {stem}',
                  f"Photograph totals: {image['counts']['misses']} missed fronts, {image['counts']['extras']} unmatched outputs, "
                  f"{image['counts']['duplicates']} in the duplicate subset")
        crop=panel['crop_xyxy']
        def overview(p,scale,bounds):
            self.box(crop,p,TEAL,1.7)
            for r in image['references']:
                if r['reference_id'] in panel['selected_misses']:self.box(r['target']['bbox_xyxy'],p,RED,1.1)
        self.picture(im,[0,0,1280,720],(M,H-249,238,134),overview)
        self.line('Full photograph. Teal window locates the close-up.',M,H-262,7.8,color=MUTED)
        xx=M+263; ww=CW-263
        self.paragraph(panel['reason'],xx,H-118,ww,10,13.5)
        misses=[m for m in self.data['misses'] if m['reference_id'] in panel['selected_misses']]
        if misses:
            details=[]
            for m in misses:
                best=m['original_stage_evidence']['best_iou_candidate']['reference_iou']
                details.append([m['display_id'],STAGE[m['loss_stage']],str(m['known_corners']),score(candidate_score(m)),f'{best:.4f}'])
            self.table([['Front','Loss stage','Known','Best eligible score','Best decoded IoU']]+details,
                       [46,91,55,113,ww-305],xx,H-171,font=7.7,padding=3.5)
        else:
            rows=[['Output','Score','Evaluation category','Nearest reference IoU']]
            for p in selected:
                rows.append([p['display_id'],score(p['prediction']['confidence']),
                             'Duplicate' if p['status']=='duplicate' else 'Matched' if p['status']=='matched' else 'Unmatched',
                             f"{p['nearest_references'][0]['iou']:.4f}"])
            self.table(rows,[65,68,132,ww-265],xx,H-174,font=8,padding=3.5)
        image_top=H-301; image_height=206; gap=18; half=(CW-gap)/2
        self.line('Original crop',M,image_top+13,10,True)
        self.line('Reference and selected model outputs',M+half+gap,image_top+13,10,True)
        self.picture(im,crop,(M,image_top-image_height,half,image_height))
        def annotated(p,scale,bounds):
            used=[]
            # Surrounding references locate the target. Selected misses are drawn last.
            refs=[r for r in image['references'] if intersects(r['target']['bbox_xyxy'],crop)]
            refs.sort(key=lambda r:r['reference_id'] in panel['selected_misses'])
            for r in refs:
                active=r['reference_id'] in panel['reference_ids']
                missed=r['reference_id'] in panel['selected_misses']
                col=RED if missed else REF
                self.box(r['target']['bbox_xyxy'],p,col,1.4 if missed else .65)
                if active:
                    for kp in r['target']['keypoints']:
                        if kp[2]==2:self.marker(kp,p,col)
                    self.label(r['display_id'],r['target']['bbox_xyxy'],p,col,bounds,used,prefer_below=True)
            for out in selected:
                col=PURPLE if out['status']=='duplicate' else TEAL if out['status']=='matched' else ORANGE
                pred=out['prediction']
                self.box(pred['bbox_xyxy'],p,col,1.15,[4,2])
                for kp,ok in zip(pred['keypoints'],out['accepted_corners']):
                    if ok:self.marker(kp,p,col,True)
                self.label(out['display_id'],pred['bbox_xyxy'],p,col,bounds,used)
            if panel['id']=='suppression_case':
                m=misses[0]; candidate=m['original_stage_evidence']['highest_score_eligible_candidate']
                self.box(candidate['prediction']['bbox_xyxy'],p,NAVY,1,[1.2,2.2])
                self.label('A9354',candidate['prediction']['bbox_xyxy'],p,NAVY,bounds,used)
        self.picture(im,crop,(M+half+gap,image_top-image_height,half,image_height),annotated)
        bottom=image_top-image_height-12
        txt=('Displayed outputs: '+', '.join(f"{p['display_id']} score {score(p['prediction']['confidence'])}" for p in selected)+'.') if selected else 'Displayed unmatched outputs: none.'
        if panel['id']=='suppression_case':
            txt+=' A9354 is the suppressed candidate, shown with a dotted navy box.'
        elif panel['id']=='double_duplicate':
            txt+=' Teal dashed box: the matched output.'
        self.paragraph(txt,M,bottom,CW,8.1,10.5)
        self.paragraph('Solid red: missed reference. Solid blue: other reference. Dashed orange: unmatched. '
                       'Dashed purple: duplicate. Circles: known corners. Crosses: accepted model corners.',
                       M,49,CW,7.3,9.2,MUTED)

    def miss_index(self):
        self.page('All 18 missed fronts','Complete miss index',
                  'Stage names refer to the original-view candidate trace. Full-image boxes determine final detection matching.')
        panel_pages={r:2+i for i,p in enumerate(self.data['recommended_panels']) for r in p['selected_misses']}
        rows=[['Photograph / front','Known corners','Box size (px)','Loss stage','Best eligible score','Best raw IoU','Case page']]
        for m in self.data['misses']:
            b=m['target']['bbox_xyxy']; raw=m['original_stage_evidence']['best_iou_candidate']
            rows.append([m['image']+' / '+m['display_id'],str(m['known_corners']),f'{b[2]-b[0]:.1f} x {b[3]-b[1]:.1f}',
                         STAGE[m['loss_stage']],score(candidate_score(m)),f"{raw['reference_iou']:.4f}",str(panel_pages[m['reference_id']])])
        self.table(rows,[165,64,88,100,108,83,CW-608],M,H-111,font=8,padding=3.5)
        self.paragraph('Best eligible score is the greatest detection score among decoded boxes with reference IoU >= 0.50. '
                       'A dash means that no such box exists. Best raw IoU is the largest decoded-box overlap, regardless of score. '
                       'Box size is measured in the original 1280 x 720 photograph. Known corners are annotation availability, not model confidence.',
                       M,76,CW,8.4)

    def unmatched_index(self):
        for first in (0,25):
            self.page(f'Unmatched outputs {first+1}-{first+25}', 'Complete unmatched-output index',
                      'Sorted by detection confidence. Duplicate outputs are included in the total of 50.')
            rows=[['Rank','Photograph / output','Score','Category','Nearest reference','IoU','Reference missed?']]
            for p in self.data['unmatched_ranked_by_confidence'][first:first+25]:
                r=p['nearest_references'][0]
                rows.append([str(p['global_extra_confidence_rank']),p['image']+' / '+p['display_id'],score(p['prediction']['confidence']),
                             'Duplicate' if p['status']=='duplicate' else 'Other unmatched',r['reference_id'].split('/')[-1],
                             f"{r['iou']:.4f}",'Yes' if r['is_missed'] else 'No'])
            self.table(rows,[39,175,64,114,130,71,CW-593],M,H-109,font=7.9,padding=2.2)
            self.paragraph('The nearest reference is selected by box IoU. When the greatest IoU is zero, the tied reference identity '
                           'is arbitrary and does not establish local association. Output IDs refer to this saved final prediction list.',
                           M,60,CW,8)

    def methods(self):
        self.page('What the cases suggest next','Interpretation and evidence',
                  'Keep the next experiment small and use the existing photographs.')
        self.paragraph('<b>1. Use a crop as a second inspection of a selected region.</b> Competing boxes can trigger a contextual '
                       'crop without consulting annotations. The crop reuses the same pixels. Enlargement changes the model input '
                       'and can help the network respond differently, but it cannot reveal a hidden surface.',M,H-122,360,10.5)
        self.paragraph('<b>2. Keep box identity and corner quality visible.</b> The strongest unmatched outputs can have incorrect '
                       'box extent. The earlier fixed-crop experiment also found higher-scoring crop outputs with worse corners. '
                       'A useful local decision must improve the final matches and extras while preserving useful coordinates.',M,H-226,360,10.5)
        self.paragraph('<b>3. A final-output trigger has a limited field of view.</b> An isolated miss may never produce competing '
                       'outputs. The fixed overlap trigger selects 16 windows on 10 photographs and covers 9 of the 18 misses. '
                       'The suppression case on page 4 also shows an eligible candidate disappearing before final outputs '
                       'are inspected. Window coverage and local decision quality are separate measurements.',M,H-331,360,10.5)
        xx=M+395; ww=CW-395
        self.line('Recorded method',xx,H-128,12,True)
        self.paragraph('Reviewed-label PR158 checkpoint. Full-image original and reflected views, with associated lower-corner '
                       'averaging. Fresh CPU records from the completed R71 control are identical to the R69 fresh baseline. '
                       'This PDF reports that control, not a crop-selected replacement.',xx,H-144,ww,9.5)
        self.paragraph('20 photographs, each 1280 x 720 pixels. Reviewed reference: 658 fronts, including 75 partial fronts '
                       'and 583 complete corner pairs. Confidence > 0.25. Matching IoU >= 0.50. Native NMS IoU > 0.70. '
                       'Predicted corner confidence >= 0.50.',xx,H-242,ww,9.5)
        self.paragraph('The archived L4 baseline reported 13 duplicates. This fresh CPU control has 14. Its 18 misses, '
                       '50 extras and complete-pair results are explicitly tied to these saved records.',xx,H-343,ww,9.2)
        url='https://github.com/Siuuuers/dl/tree/4ffcbda10cd38bc1b1fe161fa453ffb0bb3e5b18/docs/thesis/evidence'
        self.paragraph('<b>Evidence.</b> Source records are the <a href="'+url+'/crop-context-r71">R71 baseline archive</a> '
                       'and <a href="'+url+'/current-proposals-r69">R69 decoded-candidate trace</a>. '
                       '<a href="https://github.com/Siuuuers/dl/tree/codex/thesis-r56-report-and-flip-probe-20261127/docs/thesis/evidence/targeted-crop-r72">R72 evidence</a> records the fixed-window coverage. '
                       'The accompanying case manifest verifies every match and output category independently and records '
                       'the photograph hashes. The PDF builder records the exact displayed cases and output identities.',M,114,CW,9)
        self.paragraph('R001 identifies the first row of the current reference for that photograph. P001 identifies the first '
                       'saved final prediction. These display IDs need not equal historical label IDs or internal model proposal IDs.',
                       M,67,CW,8.1)

    def build(self):
        self.cover()
        for i,p in enumerate(self.data['recommended_panels'],1):self.panel(p,i)
        self.miss_index(); self.unmatched_index(); self.methods()
        self.c.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--images',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args()
    fontroot=Path('/usr/share/fonts/truetype/dejavu')
    for name,file in [('ReviewSans','DejaVuSans.ttf'),('ReviewSans-Bold','DejaVuSans-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fontroot/file)))
    pdfmetrics.registerFontFamily('ReviewSans',normal='ReviewSans',bold='ReviewSans-Bold',italic='ReviewSans',boldItalic='ReviewSans-Bold')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    data=load(args.manifest)
    assert data['verification']['independent_matching_replay_no_repository_imports']
    report=Report(data,args.output,args.images); report.build()
    reader=PdfReader(args.output)
    text='\n'.join(p.extract_text() for p in reader.pages)
    expected_misses={x['reference_id'] for x in data['misses']}
    assert report.shown_misses==expected_misses
    assert len(reader.pages)==16
    assert ';' not in text
    assert all(x['display_id'] in text for x in data['unmatched_ranked_by_confidence'])
    receipt={'schema_version':'recognition-pdf-r72-v1','pdf':{'path':str(args.output),'sha256':sha(args.output),
             'bytes':args.output.stat().st_size,'pages':len(reader.pages)},
             'manifest':{'path':str(args.manifest),'sha256':sha(args.manifest)},
             'builder':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)},
             'pages':report.pages,'all_misses_shown':sorted(report.shown_misses),
             'displayed_output_ids':sorted(report.shown_predictions),'focus_by_panel':report.focus_by_panel,
             'complete_miss_index_count':len(data['misses']),'complete_unmatched_index_count':len(data['unmatched_ranked_by_confidence']),
             'all_displayed_image_hashes_checked':True,'source_pixels_modified':False,'labels_modified':False,
             'visual_review':{'completed':False,'required':'Render and inspect all final pages.'}}
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'pdf':receipt['pdf'],'receipt':str(args.receipt),'displayed_predictions':len(report.shown_predictions)},indent=2))


if __name__=='__main__':main()
