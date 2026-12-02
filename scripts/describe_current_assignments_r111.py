#!/usr/bin/env python3
"""Extract current native assignment correspondence from retained R111 arrays only."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from probe_current_failures_r111 import read, original_boxes, iou_matrix, save, sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence', type=Path, required=True)
    ap.add_argument('--replay', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = read(args.evidence/'mechanism-results.json')
    replay = read(args.replay)
    rows = []
    for image in result['images']:
        with np.load(args.evidence/(image['image']+'-mechanism.npz')) as arrays:
            gold = replay['gold']['r111'][image['image']]
            ious = iou_matrix(original_boxes(arrays['decoded']), gold)
            groups = {g['reference_id']: g for g in image['component_groups']}
            for probe in image['probes']:
                if probe['role'] not in ('miss', 'duplicate_extra', 'duplicate_owner_match', 'suppression_competitor'):
                    continue
                assigned = []
                for anchor in groups[probe['reference_id']]['native_assigned_anchors']:
                    assigned.append({'anchor': anchor, 'level': 0 if anchor < 14720 else 1 if anchor < 18400 else 2,
                        'score': float(arrays['decoded'][0, 4, anchor]),
                        'quality_target': float(arrays['quality_targets'][0, anchor, 0]),
                        'clipped_reference_iou': float(ious[anchor, probe['reference_index']]),
                        'saved_final_selected': anchor in replay['final_anchor_ids']['reference']['one2one'][image['image']]})
                rows.append({'probe_id': probe['probe_id'], 'selected_anchor': probe['anchor'],
                    'selected_level': probe['level'], 'selected_native_foreground': probe['native_foreground'],
                    'selected_native_owner_reference': probe['native_owner_reference'],
                    'native_assigned_to_reference': assigned})
    save(args.output, {'schema': 'r111-saved-current-assignment-correspondence-v1',
        'source_result_sha256': sha(args.evidence/'mechanism-results.json'),
        'description': 'Descriptive extraction of the executed per-image R111 native assignments and saved selected probes. No additional model calls or derivatives. Clipped IoU is the recognition geometry, while native assignment uses its own detached pose-aware cost.',
        'rows': rows, 'extra_model_forwards': 0, 'extra_derivatives': 0}, True)


if __name__ == '__main__':
    main()
