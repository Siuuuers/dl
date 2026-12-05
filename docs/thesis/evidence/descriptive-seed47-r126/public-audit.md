# R126 public descriptive seed-47 audit

The two exact PR203 files at commit 2551912440984c02cba4e01a3711b517a323af53
pass their pinned hashes. All eight Markdown/JSON score rows reconcile.
Both frozen reference manifests, all forty reference label files, twenty image
identities per reference, known-corner groups, native expected-hash pointers
and the canonical runtime hash are checked using Python's standard library.

| Head | Misses | Duplicate extras | Other extras | Total extras | Pairs within 5 px | Pairs within 10 px |
|---|---:|---:|---:|---:|---:|---:|
| one2one | 11 → 15 | 1 → 1 | 18 → 19 | 19 → 20 | 570 → 567 | 582 → 580 |
| one2many | 9 → 9 | 1 → 2 | 38 → 40 | 39 → 42 | 576 → 566 | 582 → 582 |

All pair denominators are 583. R116 and R111 have identical full aggregate
measurements and change-ID lists; they score the same predictions.

One-to-one gains two reference detections and loses six. Two losses have both
known corners: new_000007/R050 and new_000059/R009. One-to-many reports detecting
all 583 complete fronts in both checkpoints, including those two. Its unchanged
miss total hides two gained and two lost one-known-corner detections.
One-to-many outputs on empty images decrease from two to zero, despite its
increase in total extras.

Conditional median endpoint errors decrease for both heads, but endpoint
availability decreases and p95 errors increase. The public summary provides no
common-endpoint distance comparison. Its medians therefore cannot establish
better localization of the same endpoints.

This is a consistency audit of reported CPU evaluation results, not an
independent replay of inference or scoring. The forty reported frozen forwards
use original views and both heads. The checkpoint files, final receipts, replay
arrays, full predictions and custom evaluation entry-point source remain private.
The native hash pointers are public; a hash of the separate evaluation driver
and its scorer integration is absent from this return.

The old training-input gate remains failed. These checkpoint differences do not
identify a label-treatment effect, repair the historical run, establish rotation
benefit or support promotion. No stage-level explanation for the fifteen misses
can be reconstructed here; the earlier seed-46 8/1/1 breakdown does not transfer.

Reproduce, or check retained outputs without writes:

    python scripts/audit_descriptive_seed47_r126.py
    python scripts/audit_descriptive_seed47_r126.py --check
