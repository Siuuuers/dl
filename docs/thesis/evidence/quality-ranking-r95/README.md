# R95 reference-informed quality-order diagnostic

## Purpose and result

This completed offline probe asks whether changing **only the suppression ordering** can address the remaining PR168 one-to-one failures. It uses the reference annotations to order boxes by their maximum ordinary IoU, so it is a hindsight diagnostic requiring labels. It is **not a runtime proposal, learned quality predictor, or optimal-performance bound**.

Counts are missed fronts / duplicate extras / other extras:

| Reference | Arm | Original confidence order | Reference-informed order |
|---|---|---:|---:|
| R73 | Fresh QFL control | 24 / 1 / 27 | 23 / 2 / 27 |
| R73 | Half-BCE/QFL candidate | 33 / 0 / 20 | 32 / 0 / 19 |
| R50 | Fresh QFL control | 21 / 1 / 28 | 21 / 2 / 29 |
| R50 | Half-BCE/QFL candidate | 30 / 0 / 21 | 30 / 0 / 21 |

The only recovered R73 identity is `new_000009/R056`. There are no lost reference identities. Complete-pair within-5-pixel and within-10-pixel identity sets remain unchanged. R50 lacks this R73-added target, so it supplies no corresponding recovery. These are two annotations of the same photographs, not independent test sets.

## Exact algorithm

1. Start from the saved native one-to-one rows after top300 and strict confidence > 0.25. Do not add a lower-score candidate.
2. For each row, compute its maximum ordinary box IoU with any reference in that photograph. Use zero for empty photographs.
3. Order rows by that value descending, original confidence descending, and original native index ascending.
4. Apply the same greedy suppression rule: suppress a row if its mutual box IoU with an already retained row is strictly greater than 0.50.
5. Preserve original confidence values, class, boxes, and keypoints. Restore original confidence/native-index order before matching, including stable handling of score ties.
6. Rerun the official matcher and corner accounting on R73 and R50.

No reference coordinates are proposed as runtime inputs. This is not a reproduction of IoU-Net: that paper learns localization confidence and also transfers classification scores during its suppression procedure. Here no model is trained and no score value is changed.

## Why the control gains a duplicate

For `new_000090/R042`, the probe prefers anchor 10633, whose reference IoU is 0.8364, over the original representative 10473, whose reference IoU is 0.7987. The original representative suppressed anchor 17317 at mutual IoU 0.5577. Its replacement overlaps that row by only 0.4802, below the fixed suppression threshold. Anchor 17317 therefore survives and becomes an additional duplicate of R042. The same effect occurs under R50 and R73.

There is another suppression side effect at `new_000010/R034`. The improved representative changes from anchor 14448 to 14608. Original anchor 14448 suppressed other-extra anchor 14449 at mutual IoU 0.7242. Its replacement overlaps 14449 by only 0.4316, so that extra survives. Under R73, removal of R056's poorly localized suppressor offsets this new other extra in the control's aggregate count. Under R50, R056 is absent from the annotations, and the control's other-extra count increases by one.

Thus even reference-informed local box quality does not guarantee the best final unique output set. It can change which third-party boxes are suppressed. A learned quality head should not be justified solely by the single R056 example.

## Reproduce

Use the PR168 extraction created by the [miss audit](../r94-return-misses/README.md). From the repository root:

```bash
python -B scripts/probe_quality_ranking_r95.py \
  --returned-evidence /tmp/r94-miss-extracted \
  --output docs/thesis/evidence/quality-ranking-r95
```

The probe uses only the standard library and existing project scoring helpers. It binds the extracted inventory to SHA256 `b2076c48cdb9d97cf99c2ad510b4a279e3ae0d07798778305394be45d6d1a513`, which belongs to the verified PR168 archive at commit `42a109b87e1d0f1c45855a00b17a714227ea35f2`. It checks 156 input files, including the core prediction/summary files, 40 label files, and 111 archived source dependencies. Local runtime helpers must match their pinned source hashes. The packaging-only notebook generator differs because PR167 subsequently added Drive mounting; it is explicitly excluded from local equality and is not used here.

All 80 baseline per-image scoring records are replayed exactly: 20 photographs × two references × two arms. This probe does not reconstruct the outer ZIP wrappers again or rerun the native model/top300 stage. Those stages are covered by the bound PR168 evidence and the preceding PR169 audit. It performs zero model forwards and zero optimizer updates.

## Files

- `summary.json`: input hashes, source hash, scope, original/probe results, gained/lost identities, complete-pair changes, and added/removed duplicate ownership.
- `cases.json.gz`: all per-image selected native indices, original and probe suppression traces, unchanged prediction records, reference-informed quality values, and official matching records.

See the [research note](../../research-quality-followups-r95.md) for the paper-supported follow-ups and their stopping conditions. The exponent-one training comparison remains a separate experiment.
