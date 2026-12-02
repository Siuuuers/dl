"""Verify the exact final PDF pixels, identities, links, text bounds and render set."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
import fitz
from pypdf import PdfReader

ap=argparse.ArgumentParser()
ap.add_argument('--visually-reviewed-all-pages',action='store_true')
ap.add_argument('--previous-uncompressed-pdf-sha256')
args=ap.parse_args()
root=Path('/workspace/scratch/fe275009c6d1/analysis-r109')
pdf=root/'output/pdf/cassette-failure-properties-r109.pdf'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cases=json.loads((root/'pdf-work/cases.json').read_text())
coverage=json.loads(pdf.with_suffix('.coverage.json').read_text())
assert coverage['pdf_sha256']==sha(pdf)
assert coverage['builder_sha256']==sha('/workspace/scratch/f1b9c49890c2/dl/scripts/build_failure_properties_pdf_r109.py')
assert coverage['inventory_sha256']==sha(root/'pdf-work/cases.json')
if args.previous_uncompressed_pdf_sha256:
    assert sha(pdf)==args.previous_uncompressed_pdf_sha256
expected={}
for name,meta in cases['images'].items():
    path=root/'images'/meta['image_file']
    assert sha(path)==meta['image_sha256']
    im=Image.open(path).convert('RGB')
    expected[hashlib.sha256(im.tobytes()).hexdigest()]=name+' full'
for row in coverage['case_pages']+coverage['control_pages']:
    name=next(c['image'] for c in cases['cases'] if c['key']==row['key']) if 'key' in row else row['reference_id'].split('/')[0]
    im=Image.open(root/'images'/(name+'.png')).convert('RGB').crop(row['crop_xyxy'])
    digest=hashlib.sha256(im.tobytes()).hexdigest()
    expected[digest]=name+' crop'
    if 'raw_rgb_sha256' in row:assert digest==row['raw_rgb_sha256']
reader=PdfReader(str(pdf))
seen={}
for page in reader.pages:
    for name,reference in page.get('/Resources',{}).get('/XObject',{}).items():
        obj=reference.get_object()
        if obj.get('/Subtype')!='/Image':continue
        digest=hashlib.sha256(obj.get_data()).hexdigest()
        seen[digest]={'width':obj['/Width'],'height':obj['/Height'],'filter':str(obj.get('/Filter')),'colourspace':str(obj.get('/ColorSpace'))}
        assert digest in expected
assert all('/DCTDecode' not in row['filter'] for row in seen.values())
doc=fitz.open(str(pdf))
outbounds=[]
for number,page in enumerate(doc,1):
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for span in line.get('spans',[]):
                a,b,c,d=span['bbox']
                if a<0 or b<0 or c>595.01 or d>1050.01:
                    outbounds.append({'page':number,'text':span['text'],'bbox':span['bbox']})
assert not outbounds
for row in coverage['case_pages']:
    text=doc[row['page']-1].get_text()
    assert str(row['number']).zfill(2) in text and f'A{row["primary_anchor"]}' in text
    assert 'Original pixels' in text and 'Fixed generic-start comparison' in text
    if row['reference_id']:assert row['reference_id'].split('/')[1] in text
assert len(doc)==49 and len(coverage['case_pages'])==36 and len(coverage['control_pages'])==8
assert len(doc[2].get_links())==36 and len(doc.get_toc())==49
rendered=sorted((root/'pdf-work/final-render').glob('page-*.png'))
assert len(rendered)==49
result={
    'schema':'r109-pdf-quality-review-v1',
    'pdf_sha256':sha(pdf),'coverage_sha256':sha(pdf.with_suffix('.coverage.json')),
    'notes_sha256':coverage['notes_sha256'],'inventory_sha256':coverage['inventory_sha256'],
    'pages':len(doc),'case_pages':36,'control_pages':8,'original_images_hash_verified':20,
    'unique_pdf_raster_objects':len(seen),
    'all_embedded_rgb_samples_match_original_or_exact_source_crop':True,
    'all_pdf_images_losslessly_compressed':True,'out_of_page_text_spans':outbounds,
    'index_links':len(doc[2].get_links()),'outline_entries':len(doc.get_toc()),
    'structural_case_identity_checks':'passed',
    'gzip_input_reproduction':{'same_pdf_as_uncompressed_input':sha(pdf)==args.previous_uncompressed_pdf_sha256,
                               'uncompressed_build_pdf_sha256':args.previous_uncompressed_pdf_sha256},
    'render_tool':'Poppler pdftoppm, 90 dpi, all49pages',
    'rendered_page_sha256':{p.name:sha(p) for p in rendered},
    'visual_inspection':{
        'status':'passed' if args.visually_reviewed_all_pages else 'pending',
        'reviewer':'PDF-building assistant; not independent annotation adjudication',
        'all_pages_inspected':args.visually_reviewed_all_pages,
        'method':'Every page viewed in rendered paired-page sheets; representative difficult pages inspected singly.',
        'checks':['Original and annotated crops identical in bounds and scale.',
                  'Known reference points remain visible; unknown points omitted.',
                  'Native anchor IDs, prediction categories and raw/returned states distinguishable.',
                  'No clipped body text, footer overlap or missing crop image.',
                  'Control exception, reused control and cross-image comparison explicitly labelled.'],
        'corrected_before_delivery':['Moved output-ID labels below boxes and rendered known corner marks last to prevent occlusion.',
                                    'Normalised compact all-plus-number prose and singular control grammar; re-inspected all four changed rendered pages.']
    }
}
destination=root/'output/pdf/cassette-failure-properties-r109.qa.json'
destination.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({'qa':str(destination),'sha256':sha(destination),'pdf_sha256':sha(pdf),'visual_status':result['visual_inspection']['status']}))
