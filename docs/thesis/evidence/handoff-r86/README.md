# Handoff reconciliation

The [published-state audit](published-state-audit.json) checks existing R81 counts, per-image totals, per-reference detection and corner counts, and the later R84 selector identities. Reproduce it from the repository root with:

```bash
python scripts/audit_thesis_handoff_r86.py --output /tmp/cassette-handoff-audit.json
```

It confirms four controls on 20 photographs and 658 reference fronts. The repeated-checkpoint totals are 65 misses, 203 extras and 52 duplicates within extras. The miss identities cover 20 distinct reference fronts. Selector categories reconstruct 44 confidence, 18 geometry and three native-NMS losses.

This is an arithmetic and identity audit. It does not rerun the absent R82 decoded-proposal trace or the R84 classification-gradient cache. Their completed results are preserved from the latest Word manuscript, with exact recovery provenance in [the report record](../report-r86/source-recovery.json). The [research note](../../research-next-step-r86.md) distinguishes these evidence states.

The [notebook delivery record](../classification-gain-r85/notebook-delivery-validation.json) verifies source bootstrapping, source pins, recipe contrasts and archived CPU-guard hashes for the two prepared training notebooks. No new training result is claimed.
