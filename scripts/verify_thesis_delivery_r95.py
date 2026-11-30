#!/usr/bin/env python3
"""Check the clarified manuscript, evidence preservation and its final Word render.

This gate verifies transcription against the hash-bound preceding report and
preservation of its scientific evidence. It does not rerun historical models
or claim that the newly prepared training experiment has completed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import fitz
from docx import Document

from build_thesis_docx_r56 import load_page_map, pages_from_pdf, parse_markdown


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check_source(root):
    thesis = root / 'docs/thesis'
    source = thesis / 'report.md'
    title, blocks, headings = parse_markdown(source)
    previous = thesis / 'history/report-r93.md'
    require(sha(previous) == '536c4779f7fe4ee0a82fec701a533390c9a17c41f43a40bd6121e288ed1cabc5',
            'Previous report snapshot differs')
    require(sha(thesis / 'history/bibliography-r93.json')
            == 'b2e988223afdf074351ec8779f757b4a2fe39d2928c6cc6b1eafafff4fb5ce96',
            'Previous bibliography snapshot differs')
    require(sha(thesis / 'history/report-validation-r93.json')
            == '4f6f5e33f2ad2925cd816c9847279343c36e8986edb9073c3c5c56efbdc9bae2',
            'Previous validation snapshot differs')
    old = parse_markdown(previous)[1]
    counts = Counter(b.kind for b in blocks)
    require(counts['table'] == 6 and counts['equation'] == 4 and counts['image'] == 1
            and len(headings) == 29, 'Condensed structure differs')
    current_text, old_text = source.read_text(), previous.read_text()
    require(';' not in current_text and 'github.com/' not in current_text,
            'Manuscript contains an internal link or prohibited prose punctuation')
    require(not re.search(r'\b(?:R9[0-5]|PR1[0-9]{2})\b', current_text),
            'Internal experiment code leaked into manuscript')
    require(len(current_text.split()) < .5 * len(old_text.split()),
            'Condensation no longer removes at least half of source words')
    abstract = current_text.split('## 1 Abstract\n', 1)[1].split('## 2 Table of Contents', 1)[0]
    abstract_words = len(abstract.split())
    require(150 <= abstract_words <= 300, 'Abstract length is outside 150–300 words')
    require([int(n) for n in re.findall(r'^Table (\d+)\.', current_text, re.M)] == list(range(1, 7)),
            'Table captions are not consecutive')
    require([int(n) for n in re.findall(r'\\tag\{(\d+)\}', current_text)] == list(range(1, 5)),
            'Equation numbers are not consecutive')
    require([(b.text, b.data) for b in blocks if b.kind == 'image']
            == [(b.text, b.data) for b in old if b.kind == 'image'], 'Explanatory figure changed')

    # The compact tables are projections of the already checked R93 tables.
    t = [b.data['rows'] for b in blocks if b.kind == 'table']
    p = [b.data['rows'] for b in old if b.kind == 'table']
    require([r[1:] for r in t[0][1:]] == [r[1:] for r in p[0][1:]], 'Data counts differ')
    benchmark = []
    for source_col, corner_row in ((1, 1), (2, 2), (2, 3)):
        misses, extras, duplicates = p[1][2][source_col], p[1][3][source_col], p[1][4][source_col]
        benchmark.append([misses, duplicates, str(int(extras)-int(duplicates)), *p[2][corner_row][1:]])
    require([r[1:] for r in t[1][1:]] == benchmark, 'Main benchmark transcription differs')
    controlled = []
    for old_table, corner_indices in ((p[3], (4, 5)), (p[4], (6, 7))):
        for col in (1, 2):
            controlled.append([old_table[1][col], old_table[3][col],
                               str(int(old_table[2][col])-int(old_table[3][col])),
                               old_table[corner_indices[0]][col], old_table[corner_indices[1]][col]])
    require([r[1:] for r in t[2][1:]] == controlled, 'Paired comparison transcription differs')
    native_filtered = next(r for r in p[21][1:] if r[0].startswith('Native') and r[1:] == ['26','25','0','25'])
    head_rows = [p[23][1], native_filtered, p[23][2], p[23][3], p[23][4], p[23][6]]
    require([r[1:] for r in t[3][1:]] == [[r[1], r[3], r[4]] for r in head_rows],
            'Head and suppression transcription differs')
    require([r[1:] for r in t[4][1:]] == [[r[1], r[3], r[4]] for r in
            (p[26][1], p[26][3], p[26][4], p[26][5])], 'Fusion transcription differs')
    sensitivity = []
    for old_table in (p[27], p[28]):
        for row in old_table[1:]:
            denominator = re.search(r'(\d+) pairs', row[0]).group(1)
            sensitivity.append([row[1], row[2], row[3] + ' of ' + denominator])
    require([r[1:] for r in t[5][1:]] == sensitivity, 'Adverse reference sensitivity differs')

    bibliography = read(thesis / 'bibliography-fyp-i.json')['entries']
    old_bib = {e['key']: e for e in read(thesis / 'history/bibliography-r93.json')['entries']}
    numbers = [int(n) for n in re.findall(r'^\[(\d+)\]', current_text, re.M)]
    first = list(dict.fromkeys(int(n) for n in re.findall(r'\[(\d+)\]',
                          current_text.split('## 10 References', 1)[0])))
    require(numbers == first == list(range(1, 16)) and len(bibliography) == 15,
            'References are not fifteen works in first-citation order')
    for e in bibliography:
        expected_entry = old_bib[e['key']]['ieee_entry']
        if e['key'] == 'feng2021tood':
            expected_entry = expected_entry.replace('3510–3519', '3490–3499')
            require(e['pages'] == '3490–3499' and e['open_access_pages'] == '3510–3519',
                    'TOOD publisher/open-access pagination differs')
        require(e['ieee_entry'] == expected_entry, 'Retained source metadata differs')
        require(f"[{e['reference_number']}] {e['ieee_entry']}" in current_text,
                'Bibliography and manuscript entry differ')

    followup_folder = thesis / 'evidence/next-hypotheses-r94'
    followup = read(followup_folder / 'summary.json')
    require(followup['preregistration_sha256'] == sha(followup_folder / 'preregistration.json')
            == '1432e8b5af2f58ca30a8dc3957073f3987da267aadff015307f6db1ec3739ca7'
            and followup['audit_script_sha256'] == sha(followup_folder / 'audit.py'),
            'Guarded-fusion protocol or analysis source differs')
    candidate = 'corner_corroborated_box_average050'
    for reference, expected in (('r50', (19, 1, 29)), ('r73', (22, 1, 28))):
        row = followup['totals'][reference][candidate]
        require(tuple(row[k] for k in ('fn', 'duplicate_fp', 'other_fp')) == expected
                and row['fp'] == row['duplicate_fp'] + row['other_fp']
                and followup['changes'][reference][candidate] == {
                    'gained_fronts': [], 'lost_fronts': ['new_000009/R051']},
                'Guarded-fusion adverse result differs')
    require(followup['exact_control_image_evaluations'] == 80
            and all(followup[k] == 0 for k in ('new_model_forwards', 'new_optimizer_updates',
                                              'new_parameter_backward_calls')),
            'Guarded-fusion evidence scope differs')
    previous_receipt = read(thesis / 'history/report-validation-r93.json')
    preserved = dict(previous_receipt['preserved_historical_scientific_files_sha256'])
    preserved.update({p: digest for p, digest in previous_receipt['delivery_files_sha256'].items()
                      if p.startswith(('data/', 'scripts/', 'notebooks/', 'docs/thesis/evidence/'))})
    for name, digest in preserved.items():
        require(sha(root / name) == digest, 'Historical scientific artifact changed: ' + name)
    r94_snapshot = thesis / 'history/report-r94.md'
    require(sha(r94_snapshot) == '1feebe31b0af632873e7a1cf6f4a78cae428623fb0dacca8c9f2d2cac72050dc',
            'Pre-clarification report snapshot differs')
    require(sha(thesis / 'history/bibliography-r94.json') == 'fbebedebd0bd4a52aa2217fa6692fb2c75c32ed4eca0556b4fd2d35d37625fce',
            'Pre-clarification bibliography snapshot differs')
    require(sha(thesis / 'history/report-validation-r94.json') == '28634fc9b6b927ca5a972adf9ea20e07a3e077fad7567c877c4bbc85e5f80a68',
            'Pre-clarification validation snapshot differs')
    prior_blocks = parse_markdown(r94_snapshot)[1]
    require([b.data for b in blocks if b.kind == 'table'] == [b.data for b in prior_blocks if b.kind == 'table'],
            'Clarity edit changed a data table')
    require([b.text for b in blocks if b.kind == 'equation'] == [b.text for b in prior_blocks if b.kind == 'equation'],
            'Clarity edit changed an equation')
    frozen_training = {
        'notebooks/baomai_one2one_background_r94.ipynb': '336078b31b2da373e3f4a6d306f080b39e4533665e3382cc78c9d7e6fa6c6b5c',
        'scripts/one2one_background_r94.py': 'cba0c077e6f3b26c0e8d50dbb889cec7642d04608fb41421c71c3af400cca6bb',
        'scripts/run_one2one_background_r94.py': 'ecb483239173ef8d3c46cd8e5a1e7efa3d03134f57ac21dbaa5b82d809099033',
        'scripts/build_one2one_background_r94_notebook.py': '05caa9c7358922fbc36ec9bb7d3e2aae3f84079a6b4e926dfca4ef064c47db40',
    }
    for name, digest in frozen_training.items():
        require(sha(root / name) == digest, 'Running training source changed: ' + name)
    empirical_path = thesis / 'evidence/reader-audit-r95/empirical-claims.json'
    empirical = read(empirical_path)
    require(empirical['status'] == 'passed' and empirical['tables_verified'] == 6
            and empirical['checks_passed'] == 30
            and all(c['status'] == 'pass' for c in empirical['checks']),
            'Empirical claim audit is incomplete')
    for name, digest in empirical['inputs_sha256'].items():
        require(sha(root / name) == digest, 'Empirical input changed: ' + name)
    require(empirical['audit_script_sha256'] == sha(thesis / 'evidence/reader-audit-r95/audit_empirical.py'),
            'Empirical audit script changed')
    concentration_path = thesis / 'evidence/photo-concentration-r95/summary.json'
    concentration = read(concentration_path)
    require(concentration['status'] == 'passed' and len(concentration['comparisons']) == 3
            and all(concentration[k] == 0 for k in
                    ('model_calls', 'optimizer_updates', 'threshold_changes', 'reference_changes'))
            and not concentration['independent_capture_sessions_established']
            and not concentration['deployment_claim'], 'Concentration audit scope differs')
    for name, record in concentration['inputs'].items():
        if '::' not in name:
            require(sha(root / name) == record['sha256'], 'Concentration input changed: ' + name)
    return title, headings, {
        'empirical_claim_checks': empirical['checks_passed'],
        'empirical_claims_sha256': sha(empirical_path),
        'photo_concentration_summary_sha256': sha(concentration_path),
        'photo_concentration_checks': sum(concentration['verification']['assertions'].values()),
        'prior_condensed_source_whitespace_words': len(r94_snapshot.read_text().split()),
        'running_training_source_sha256': frozen_training,
        'clarity_edit_preserves_all_tables_and_equations': True,
        'abstract_words': abstract_words, 'tables': counts['table'],
        'numbered_major_equations': counts['equation'], 'figures': counts['image'],
        'decimal_headings_in_contents': len(headings), 'references': len(bibliography),
        'source_whitespace_words': len(current_text.split()),
        'previous_source_whitespace_words': len(old_text.split()),
        'main_body_whitespace_words': len(current_text.split('## 3 Introduction',1)[1]
                                        .split('## 10 References',1)[0].split()),
        'source_word_reduction_fraction': 1-len(current_text.split())/len(old_text.split()),
        'table_numeric_cells_verified_against_previous_report': True,
        'adverse_reference_comparisons_preserved': True,
        'historical_scientific_files_sha256': preserved,
        'historical_preservation_is_new_model_execution': False,
        'first_citation_numbers': first,
        'guarded_fusion_summary_sha256': sha(followup_folder / 'summary.json'),
        'guarded_fusion_cases_sha256': sha(followup_folder / 'cases.json.gz'),
        'guarded_fusion_model_forwards': 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-only', action='store_true')
    parser.add_argument('--docx', type=Path)
    parser.add_argument('--render-dir', type=Path)
    parser.add_argument('--page-map', type=Path)
    parser.add_argument('--headings', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    thesis, folder = root / 'docs/thesis', root / 'docs/thesis/evidence/report-r95'
    title, headings, result = check_source(root)
    if args.source_only:
        print(json.dumps({'status':'passed', 'scope':'condensed_source_and_preserved_evidence',
                          **{k:v for k,v in result.items() if k!='historical_scientific_files_sha256'}}))
        return
    require(all((args.docx,args.render_dir,args.page_map,args.headings)), 'Final render paths required')
    source = thesis / 'report.md'
    pdf = args.render_dir / (args.docx.stem + '.pdf')
    document = Document(args.docx)
    require(len(document.tables) == 10 and len(document.element.body.xpath('.//m:oMath')) == 4
            and len(document.inline_shapes) == 1, 'Final native Word structure differs')
    normal = document.styles['Normal']
    require(normal.font.name == 'Times New Roman' and normal.font.size.pt == 12
            and abs(normal.paragraph_format.line_spacing-1.15) < 1e-12,
            'Body type size, font or spacing changed')
    for section in document.sections:
        require(abs(section.page_width.inches-8.5)<.005 and abs(section.page_height.inches-11)<.005
                and all(abs(getattr(section, side+'_margin').mm-25)<.01
                        for side in ('left','right','top','bottom')), 'Page or margin geometry differs')
    actual = pages_from_pdf(pdf, headings)
    require(load_page_map(args.page_map, headings) == actual, 'Contents page numbers are not stable')
    manifest = read(args.headings)
    require(manifest['source_sha256'] == sha(source) and manifest['toc_has_page_numbers']
            and {h['id']:h['page'] for h in manifest['headings']} == actual, 'Heading manifest differs')
    with fitz.open(pdf) as rendered:
        page_count = len(rendered)
    equation_path = folder / 'equation-layout-validation.json'
    equation = read(equation_path)
    require(equation['status']=='passed' and equation['source_sha256']==sha(source)
            and equation['docx_sha256']==sha(args.docx) and equation['rendered_pdf_sha256']==sha(pdf)
            and equation['structure']['data_tables']==6
            and equation['structure']['equation_layout_rows']==4, 'Equation layout receipt differs')
    pages, visual_paths = [], sorted(folder.glob('visual-pages-*.json'))
    for path in visual_paths:
        receipt=read(path)
        require(receipt['status']=='passed' and not receipt['blocking_defects']
                and receipt['docx_sha256']==sha(args.docx) and receipt['pdf_sha256']==sha(pdf)
                and receipt['final_report_page_count']==page_count, 'Visual receipt differs')
        require(receipt['pages_reviewed']==[p['page'] for p in receipt['pages']], 'Page details differ')
        for page in receipt['pages']:
            require(page['individually_opened_full_resolution']
                    and page['no_clipping_overlap_broken_glyphs_or_footer_collision']
                    and page['png_sha256']==sha(args.render_dir/f"page-{page['page']}.png"),
                    'Page lacks an individual review of delivered bytes')
            pages.append(page['page'])
    require(sorted(pages)==list(range(1,page_count+1)), 'Final visual review incomplete or duplicated')
    result.update(schema='fyp-i-report-validation-r95-clarity-v1', status='passed', title=title,
                  validated_at=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
                  report_source_sha256=sha(source), docx_filename=args.docx.name,
                  docx_sha256=sha(args.docx), docx_bytes=args.docx.stat().st_size,
                  rendered_pdf_sha256=sha(pdf), pages=page_count, heading_page_map=actual,
                  all_final_pages_visually_reviewed=True,
                  visual_receipts=[str(p.relative_to(root)) for p in visual_paths],
                  equation_validation_sha256=sha(equation_path),
                  page_map_sha256=sha(args.page_map), headings_manifest_sha256=sha(args.headings),
                  previous_validation='history/report-validation-r94.json',
                  previous_validation_sha256=sha(thesis/'history/report-validation-r94.json'),
                  validator_model_forwards=0, validator_optimizer_updates=0,
                  new_training_accuracy_claim=False)
    paths=[source,thesis/'bibliography-fyp-i.json',thesis/'requirements.md',
           thesis/'report-source-map.md',thesis/'clarity-and-evidence-r95.md',Path(__file__),
           root/'scripts/build_thesis_docx_r56.py',root/'scripts/verify_thesis_equations_r60.py',
           equation_path,*visual_paths]
    paths += sorted((thesis/'evidence/reader-audit-r95').glob('*.json'))
    paths += sorted((thesis/'evidence/reader-audit-r95').glob('*.py'))
    paths += sorted((thesis/'evidence/photo-concentration-r95').glob('*'))
    result['delivery_files_sha256']={str(p.relative_to(root)):sha(p) for p in paths}
    (thesis/'report-validation-fyp-i.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'passed','pages':page_count,'tables':6,'equations':4,
                      'headings':29,'abstract_words':result['abstract_words'],
                      'source_word_reduction_fraction':result['source_word_reduction_fraction']}))


if __name__=='__main__':
    main()
