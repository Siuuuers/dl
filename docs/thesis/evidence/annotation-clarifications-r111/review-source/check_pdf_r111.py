import hashlib,json
from pathlib import Path
import fitz
from PIL import Image
root=Path('/workspace/scratch/fe275009c6d1/analysis-r111/pdf-build')
pdf=root/'output/pdf/cassette-annotation-clarifications-r111.pdf'
coverage_path=pdf.with_suffix('.coverage.json');coverage=json.loads(coverage_path.read_text())
doc=fitz.open(pdf)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert len(doc)==coverage['page_count']==13
assert sha(pdf)==coverage['pdf_sha256']
assert len({p['mark_id'] for p in coverage['pages'] if p['kind']=='user_mark'})==8
checks=[]
for page,c in zip(doc,coverage['pages']):
 assert page.rect.width==595 and page.rect.height==1050
 spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
 assert all(0<=s['bbox'][0]<=s['bbox'][2]<=595.1 and 0<=s['bbox'][1]<=s['bbox'][3]<=1050.1 for s in spans)
 text=page.get_text()
 result={'page':page.number+1,'text_spans':len(spans),'text_bounds_passed':True,'kind':c['kind']}
 if c['kind']=='user_mark':
  assert c['mark_id'] in text and c['source_image'] in text
  pixels={}
  for item in page.get_images(full=True):
   pix=fitz.Pixmap(doc,item[0])
   assert pix.n==3
   pixels[hashlib.sha256(pix.samples).hexdigest()]=item[0]
  native=Image.open(Path('/workspace/scratch/fe275009c6d1/analysis-r111/images')/(c['source_image']+'.png')).convert('RGB')
  hashes=[hashlib.sha256(native.tobytes()).hexdigest(),c['original_pixels']['raw_rgb_sha256'],c['marked_excerpt']['raw_rgb_sha256']]
  assert all(h in pixels for h in hashes)
  assert c['original_pixels']['raw_rgb_sha256']==c['overlay']['raw_rgb_sha256']
  assert hashlib.sha256(native.crop(c['original_pixels']['crop_xyxy']).tobytes()).hexdigest()==hashes[1]
  labels=c['overlay']['annotation_labels']
  for i,a in enumerate(labels):
   ab=a['box_pt']
   for b in labels[:i]:
    bb=b['box_pt'];assert not (ab[0]<bb[2] and ab[2]>bb[0] and ab[1]<bb[3] and ab[3]>bb[1])
  for key in ('original_pixels','overlay','marked_excerpt'):
   rec=c[key];xref=pixels[rec['raw_rgb_sha256']]
   x,y,w,h=rec['fitted_rect_pt'];want=(x,1050-y-h,x+w,1050-y)
   rects=[tuple(r) for r in page.get_image_rects(xref)]
   assert any(max(abs(a-b) for a,b in zip(want,r))<.001 for r in rects),(c['mark_id'],key,want,rects)
  result.update(mark_id=c['mark_id'],lossless_embedded_pixel_hashes_verified=3,label_collision_check_passed=True,
                original_and_overlay_crop_identical=True,embedded_image_positions_verified=3)
 checks.append(result)
result={'schema':'r111-pdf-structural-qa-v1','status':'passed','pdf_sha256':sha(pdf),'coverage_sha256':sha(coverage_path),
 'pages':len(doc),'all_pages_text_bounds_passed':True,'source_pixel_checks':24,
 'rendering':{'engine':'Poppler pdftoppm','dpi':90,'pages':13},'checks':checks,
 'visual_inspection':'Separate final rendered-page inspection recorded by the builder agent; this checker does not infer visual quality from extracted text.'}
output=root/'output/pdf/cassette-annotation-clarifications-r111.structural-qa.json'
output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({'status':'passed','pages':13,'source_pixel_checks':24,'pdf_sha256':sha(pdf),'report':str(output)}))
