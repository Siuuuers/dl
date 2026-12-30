# R146 — completed frozen orientation sensitivity

R146 executes one original-view numerical parity check and 48 fixed views of
eight detector-fit photographs. The checkpoint receives no optimizer updates.
Both trained heads share each forward. This is **in-sample perturbation
sensitivity**, not a new recognition policy or unseen-recording improvement.

No new Colab notebook is needed for the completed experiment. Its full
interpretation, equations and literature are in
[research-orientation-sensitivity-r146.md](../../research-orientation-sensitivity-r146.md).

## Main result

All counts below use the same **136 complete known-corner pairs**. Each counted
pair has both ordered endpoint errors within the stated original-image radius,
with the unchanged confidence conditions and one-to-one maximum matching.

| View | Primary at 5 px | Primary at 10 px | Alternate at 5 px | Alternate at 10 px |
|---|---:|---:|---:|---:|
| Original native input | 129 | 135 | 130 | 135 |
| Canvas −20° | 50 | 85 | 45 | 96 |
| Canvas −10° | 106 | 124 | 109 | 127 |
| Canvas 0° | 127 | 135 | 128 | 135 |
| Canvas +10° | 101 | 125 | 110 | 127 |
| Canvas +20° | 24 | 37 | 45 | 65 |

Every occupied photograph loses primary pair coverage at both twenty-degree
views. Native original versus canvas zero changes two five-pixel pairs per
head; nonzero-rotation differences are much larger. These numbers are **not**
the earlier 666-front DEV or 910-front C detection miss/extra totals.

At +20 degrees, primary coverage before final postclip suppression is already
only 26 pairs at five pixels and 39 at ten pixels, versus 128 and 135 in the
zero native control. The fixed final suppression reduces those counts to 24
and 37. A final-suppression change alone cannot recover most of this decline.

The head comparison depends on the radius and weighting. For symmetric ±20
changes versus zero, the five-pixel primary-minus-alternate photograph
directions are three worse, two better and one tied; at ten pixels they are
five worse and one tied. Both heads are sensitive. The two dense frame
photographs contribute 86/136 pairs, so per-photo and equal-photo-weighted
results accompany pooled counts.

![Fixed-view complete-pair coverage](r146-orientation-response.png)

## Files

- [protocol.json](protocol.json), [panel.json](panel.json) and
  [source-seal.json](source-seal.json): prospective views, source-only selection,
  measurements and nine sealed implementation/input/test files. The seal was
  written before any R146 model load or forward.
- [preflight.json](preflight.json): independent geometry, source-panel and
  code review, plus the eleven focused test cases.
- [numerical-parity.json](numerical-parity.json): exact retained identities and
  bounded numerical comparison with the original Colab output.
- [execution.json](execution.json): completed one-load/49-forward receipt,
  unchanged FP32 state and hashes for all private execution artifacts.
- [results.json](results.json): all native/final endpoint and enclosure-proxy
  results, anonymous per-photo measurements, matched-pair ambiguity, fixed
  contrasts and source bindings.
- [independent-audit.json](independent-audit.json): 9,702 checks from a separate
  cached implementation, with no new model forward.
- [orientation_sensitivity_r146.py](../../../../scripts/orientation_sensitivity_r146.py):
  deterministic source selection, rendering, exact point transforms and metrics.
- [run_orientation_sensitivity_r146.py](../../../../scripts/run_orientation_sensitivity_r146.py):
  authenticated frozen execution and retained-output parity gate.
- [analyze_orientation_sensitivity_r146.py](../../../../scripts/analyze_orientation_sensitivity_r146.py):
  cached analysis with public/private separation.
- [audit_orientation_sensitivity_r146.py](../../../../scripts/audit_orientation_sensitivity_r146.py):
  independent tensor reconstruction, dense-anchor/postclip replay and scoring.
- [plot_orientation_sensitivity_r146.py](../../../../scripts/plot_orientation_sensitivity_r146.py):
  figure generation from the complete aggregate result.

The three focused fixture files are
[test_orientation_sensitivity_r146.py](../../../../tests/test_orientation_sensitivity_r146.py),
[test_run_orientation_sensitivity_r146.py](../../../../tests/test_run_orientation_sensitivity_r146.py)
and [test_analyze_orientation_sensitivity_r146.py](../../../../tests/test_analyze_orientation_sensitivity_r146.py).

## Source and execution contract

The panel contains six occupied and two empty F photographs, selected by a
fixed hash rank within source/emptiness strata. It has 146 fronts and 278 known
endpoints: 136 complete pairs, six one-known fronts and four zero-known fronts.
The private source-role manifest and unchanged public R144 input capsule bind
the original labels. Selected image bytes and decoded RGB digests are verified.
Neither source selection nor view selection uses new detector outcomes.

Every source is 1280 by 720 pixels. Canvas views are 1472 square, with RGB114
padding, no resize/crop and fixed clockwise angles −20, −10, 0, +10 and +20.
Zero copies pixels by integer translation (96, 376); nonzero views use
bilinear interpolation. Raw keypoints remain unclamped and are inverse-mapped
before original-support checks. Boxes are clipped for the existing output
rules, and rotated reference enclosures remain secondary geometric proxies.

The execution authenticates the exact 106,701,518-byte final R144 checkpoint,
the original native archive and all 134 files in its recorded implementation
closure. The FP32 loaded-state digest is unchanged after execution. Runtime:
Python 3.13.5; Torch 2.14.1+cpu; Torchvision 0.29.1+cpu; Ultralytics 8.4.182;
NumPy 2.4.6; Pillow 13.0.0; OpenCV headless 5.0.0.93. All twelve recorded native
implementation hashes agree with the original export. Two CPU threads and one
interop thread are fixed. Recorded execution elapsed time is 154.29 seconds;
it is not a production latency benchmark.

The parity photograph is one previously inspected C original, selected from
the authenticated prior census. Its input tensor and retained anchor/suppression
identities match exactly. Maximum retained-coordinate error is 0.0001221 px,
and maximum probability error is 8.047e-7. Both are inside the declared bounds.
The complete decoded hashes differ; full-array numerical parity is not claimed
because those original numerical arrays were not retained. No transformed C
or DEV forward is performed.

## Reproduction

Use a clean checkout containing this study and the recorded CPU environment.
Keep authorized model/images/native diagnostics and all detailed outputs
outside Git. The input `audit.json` is the original R144 F/C role manifest;
the images directory contains the eight exact source files selected by code.
Supply the authenticated original parity photograph separately. Output paths
must be fresh.

```sh
python scripts/run_orientation_sensitivity_r146.py \
  --protocol docs/thesis/evidence/orientation-sensitivity-r146/protocol.json \
  --protocol-sha256 37838664a7a728b73d3cad48b16e1a4b793a47f5b816f81786dd01c4d21fdfe9 \
  --source-seal docs/thesis/evidence/orientation-sensitivity-r146/source-seal.json \
  --weights /private/r144/last.pt \
  --roles /private/r144/audit.json \
  --native-archive /private/r144/native-diagnostics.zip \
  --images /private/r146/images \
  --parity-image /private/r144/parity-original.png \
  --output /private/r146/fresh-run

python scripts/analyze_orientation_sensitivity_r146.py \
  --run-directory /private/r146/fresh-run \
  --protocol docs/thesis/evidence/orientation-sensitivity-r146/protocol.json \
  --protocol-sha256 37838664a7a728b73d3cad48b16e1a4b793a47f5b816f81786dd01c4d21fdfe9 \
  --source-seal docs/thesis/evidence/orientation-sensitivity-r146/source-seal.json \
  --roles /private/r144/audit.json \
  --output /private/r146/analysis/results.json \
  --private-output /private/r146/analysis/details.json.gz

python scripts/audit_orientation_sensitivity_r146.py \
  --repo . \
  --run /private/r146/fresh-run \
  --roles /private/r144/audit.json \
  --images /private/r146/images \
  --parity-image /private/r144/parity-original.png \
  --public /private/r146/analysis/results.json \
  --private /private/r146/analysis/details.json.gz \
  --output /private/r146/analysis/independent-audit.json

python -m unittest discover -s tests \
  -p 'test_*orientation_sensitivity_r146.py' -v
```

Keep analysis artifacts **outside the raw run directory**: execution
authentication requires its exact recorded inventory. The analyzer and audit
consume cached data only. The portable independent audit imports neither
repository scoring modules nor the detector runtime; it checks 49 source-derived
input tensors, 98 dense head arrays and 192 view/head/stage snapshots. Native
ordinary NMS is source-reviewed rather than separately rerun by that audit.

To regenerate the figure from an aggregate result:

```sh
python scripts/plot_orientation_sensitivity_r146.py \
  --results /private/r146/analysis/results.json \
  --output /private/r146/analysis/orientation-response.png
```

## Interpretation limits and next step

The proposed cached decomposition has since completed in [R147](../../research-orientation-failure-r147.md). Its raw geometry limits and separate score masks supersede the pending-analysis status below without changing R146 results.

These F sources have already trained the detector. Their rotations share
source content and do not supply independent test observations. Equal family
representation does not estimate the operating distribution. The endpoint
metric omits unknown pairs, while the secondary box proxy keeps all fronts.
Matched-pair errors are truncated by the matching radius. Exact gained/lost
reference ownership can depend on deterministic assignment where graph
ambiguity exists; final primary five-pixel graphs are unambiguous.

At +20 degrees, primary produces zero unmatched enclosure boxes but misses
104 reference proxies and retains only 24 five-pixel pairs. Extra reduction
must therefore be read with coverage. Primary stays empty on both empty
photographs at every view; alternate produces additional empty-photo outputs
on some canvas views. No invalid box occurs in the measured snapshots.

The next focused question is a separately declared, zero-forward dense-output
decomposition of scores, point confidence, localization and output-selection
limits. A later single paired orientation-training comparison needs a target
geometry audit and fixed original-view objectives. R146 selects no training
amplitude, threshold, view-fusion method or deployment change. It preserves
the earlier R127 result and the source-bound historical R100 manuscript.
