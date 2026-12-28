"""Independent source-label counts, not consumed-target or recognition evidence."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

BASE = Path('/workspace/scratch/07941ed53701')
OUT = BASE / 'working/r139-audit'
WORK = BASE / 'r139-cpu-v1'
plan = json.loads((WORK / 'staging.json').read_text())
s = plan['slot_schedule']
rows = {}
for entry in plan['roles']['candidate']:
    if entry['split'] != 'train':
        continue
    path = WORK / 'datasets/candidate' / entry['label']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['label_sha256']
    rows[entry['id']] = [[float(v) for v in line.split()] for line in path.read_text().splitlines() if line.strip()]
groups = {i: Counter(sum(row[v] > 0 for v in (7, 10)) for row in r) for i, r in rows.items()}
nonempty = sorted(set(s['base_image_ids']) - set(s['empty_image_ids']))
fields = {'domain': 'r139/omission-order-v1', 'seed': 47, 'image_ids': nonempty}
seed = int(hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(',', ':')).encode()).hexdigest(), 16)
omission = list(nonempty)
random.Random(seed).shuffle(omission)
assert omission == s['omission_order']
exposure = {'reference': Counter({i: 200 for i in s['base_image_ids']}),
            'candidate': Counter({i: 200 for i in s['base_image_ids']})}
exposure['candidate']['frame_0127'] = 200
for epoch in range(200):
    exposure['candidate'][omission[epoch % 129]] -= 1
totals = {}
for role in exposure:
    counts = {k: sum(exposure[role][i] * groups[i][k] for i in rows) for k in range(3)}
    totals[role] = dict(fronts=sum(counts.values()), zero_known=counts[0], one_known=counts[1], two_known=counts[2])
parent_exposure = json.loads((OUT / 'source-target-exposure.json').read_text())
assert totals == parent_exposure['source_label_exposures']
observations = []
for number, row in enumerate(rows['frame_0127'], 1):
    n = sum(row[v] > 0 for v in (7, 10))
    if n < 2:
        width, height = row[3] * 1280, row[4] * 720
        observations.append(dict(row=number, known_corners=n, width_px=width,
                                 height_px=height, shorter_side_at_most_12=min(width, height) <= 12))
parent_sizes = json.loads((OUT / 'bank-descriptive-sizes.json').read_text())
assert len(observations) == parent_sizes['incomplete_corners'] == 10
assert sum(r['shorter_side_at_most_12'] for r in observations) == parent_sizes['incomplete_shorter_side_at_most_12'] == 0
for actual, expected in zip(observations, parent_sizes['rows']):
    assert actual['row'] == expected['row'] and actual['known_corners'] == expected['known_corners']
    assert abs(actual['width_px'] - expected['width_px']) < 1e-8
    assert abs(actual['height_px'] - expected['height_px']) < 1e-8
assert groups['frame_0127'] == Counter({2: 33, 1: 10})
report = dict(schema='r139-independent-source-exposure-audit-v1', status='pass',
              schedule_sha256=s['sha256'], source_target_exposure=totals,
              delta={k: totals['candidate'][k]-totals['reference'][k] for k in totals['reference']},
              new_bank_one_known_count=10, new_bank_zero_known_count=0,
              one_known_shorter_side_min_pixels=min(min(r['width_px'], r['height_px']) for r in observations),
              one_known_shorter_side_at_most_12_count=0,
              evidence_scope='Prospective source-label presentations before native augmentation; no new model calls.',
              interpretation=['Equal image presentations and optimizer budgets do not imply equal object exposure.',
                              'The fixed new photograph adds no zero-known front or one-known front with shorter source-box side at most12px.',
                              'This narrow bank cannot test all thin or zero-corner appearances; keep it unchanged for the declared contrast.'])
(OUT / 'independent-source-exposure-audit.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
