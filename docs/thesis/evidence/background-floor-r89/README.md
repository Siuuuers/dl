# Fixed-target background-only mixture check

30 November 2026, Asia/Hong_Kong.

This completed scalar probe checks one **conditional research hypothesis**: retain exponent-two QFL for native foreground assignments and use the already fixed 50:50 BCE/QFL mixture only for native background assignments. The existing global-mixture diagnostic remains a separate comparator. Neither variant has been trained or evaluated as a recognition method.

The probe uses synthetic probabilities, detached targets and Boolean foreground flags. It checks 280 analytic derivatives against independent central finite differences, with maximum absolute error below 8 × 10⁻¹¹, and verifies exact foreground loss and derivative preservation on 60 fixtures. A foreground fixture with target zero verifies that `q == 0` must not substitute for native assignment membership. A positive-target background fixture is rejected as inconsistent with the native classification target convention.

At an unassigned score of 0.25, QFL's logit derivative is 0.1703807772 times BCE. Either 50:50 mixture gives 0.5851903886 times BCE for that background case. At high background scores QFL can already have a larger derivative, so the mixture is not universally stronger. Two positively assigned predictions at their same above-cutoff target remain a counterexample to any claim that the mixture ensures uniqueness.

“Foreground gradients preserved” means only direct derivatives with respect to fixed classification logits, at unchanged targets and mask. Background updates can still change shared features, future assignments, geometry and useful detections. An evaluation match can be unassigned by the training assigner. This is why evaluation false positives cannot define the treatment mask.

- [Exact numerical evidence and limits](scalar-proof.json)
- [Inspectable example table](examples.csv)
- [Reproducible script](../../../../scripts/probe_background_floor_r89.py)
- [Research decision and source interpretation](../../research-next-methods-r89.md)

Run from the repository root:

```bash
python3 scripts/probe_background_floor_r89.py --output docs/thesis/evidence/background-floor-r89
```

The probe executes zero model forwards and zero optimizer updates. It measures no actual cassette assignment and changes no trained model, threshold or annotation. Any later model comparison must retain the native target-sum normalizer, classification gain and branch weights, and assess the actual error cases before a training decision.
