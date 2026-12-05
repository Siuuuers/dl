#!/usr/bin/env python3
"""Plot the verified public per-epoch aggregate; no original traces are implied."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import audit_training_pair_return_r122 as audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=audit.ROOT / audit.ARCHIVE_PATH)
    parser.add_argument('--output-dir', type=Path,
                        default=audit.ROOT / 'docs/thesis/evidence/training-pair-return-r122/figures')
    args = parser.parse_args()
    data = args.archive.read_bytes()
    audit.check_archive_bytes(data)
    members = audit.read_members(data)
    _, rows = audit.validate_payload(members['audit.json'], members['epoch-mismatches.csv'])
    epochs = [r['epoch'] for r in rows]
    total = [r['image_tensor_hash_mismatches'] for r in rows]
    untreated = [r['hash_mismatches_without_edited_images'] for r in rows]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'svg.hashsalt': 'r122-public-aggregate'})
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    fig.subplots_adjust(left=.075, right=.985, top=.74, bottom=.22)
    fig.text(.075, .94, 'Where paired training inputs differed', size=18, weight='bold', color='#17354c')
    fig.text(.075, .875, 'PR #200 public aggregate: 1,050 unequal batch hashes out of 7,200 (14.6%)',
             size=11, color='#475569')
    ax.axvspan(110.5, 160.5, color='#eef2f5', zorder=0)
    ax.fill_between(epochs, untreated, color='#bfd9e7', alpha=.85,
                    label='Neither edited image in the differing batch', zorder=2)
    ax.plot(epochs, total, color='#17658a', lw=1.25, label='All differing batches', zorder=3)
    ax.text(135.5, 12.4, 'Epochs 111–160\n0 differences in 1,800 batches',
            ha='center', va='center', color='#334155', size=10)
    ax.set_xlim(.5, 200.5)
    ax.set_ylim(0, 18)
    ax.set_xticks([1, 50, 100, 150, 200])
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xlabel('Training epoch', labelpad=8)
    ax.set_ylabel('Different batches (of 36)', labelpad=8)
    ax.grid(axis='y', color='#dfe6eb', lw=.6, zorder=1)
    ax.tick_params(axis='both', length=0, pad=5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc='lower left', bbox_to_anchor=(.065, .07),
               frameon=False, ncol=2, fontsize=9)
    fig.text(.075, .025, 'The highlighted interval was identified after review. It is not a verified restart boundary or a causal finding.',
             size=8.5, color='#64748b')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        fig.savefig(args.output_dir / f'epoch-input-mismatches-r122.{extension}', dpi=180,
                    facecolor='white', metadata={'Date': None} if extension == 'svg' else {})
    svg_path = args.output_dir / 'epoch-input-mismatches-r122.svg'
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')
    plt.close(fig)
    files = sorted(args.output_dir.glob('epoch-input-mismatches-r122.*'))
    receipt = {'schema': 'training-pair-return-r122-figure-v1',
        'input_archive_sha256': hashlib.sha256(data).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source': 'PR200 published aggregate, original traces unavailable',
        'plotted_epochs': len(rows), 'total_mismatches': sum(total),
        'mismatches_without_edited_images': sum(untreated), 'post_hoc_interval': [111, 160],
        'files_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (args.output_dir / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'outputs': [str(p) for p in files], 'epochs': len(rows)}))


if __name__ == '__main__':
    main()
