# PR172 / R95 return audit

The audit binds to return commit `df1b8f5578b1ea421815753ce8c5099a19feb0a3` and training source commit `537426e081c0f793507c1fcfc5dbc7c1a42bfe88`. See the [research interpretation](../../research-r95-return-r97.md).

## Files

- `baseline-audit.json`: byte/source/input/training verification, exact primary replay, stage counts and protection-group summaries.
- `summary.json`: baseline evidence plus exact cached confidence-event comparisons and limitations.
- `new-losses.json`: full raw-geometry, score-gate and corresponding-anchor witnesses for the seven newly lost fronts under both references.
- `misses.json.gz` and `misses.csv`: every one-to-one miss in both arms and references, including top300, suppression and geometry stages.
- `protection-outcomes.json.gz`: complete frozen-group baseline/candidate identity, anchor and corner outcomes, reproduced exactly from the return.
- `confidence-curves.csv`: every attainable score-event state with strict threshold, original event probability and binary32 bit pattern. Threshold values must not be rounded for reproduction.
- `new-loss-score-transitions.json`: fresh-matching recovery transitions for the seven identities in both arms and references.
- `validation.json`: source/dependency and generated machine-evidence hashes, verification scope, and zero-new-inference/training counters.

The validation artifact list covers script-generated machine evidence; this README and the interpretation note are not inputs to that computation. The original return wrappers, reconstructed archive and full model streams remain in scratch and are not duplicated in this evidence folder.

## Reproduction

Use a clean full checkout of the pinned R95 source, the original photo/initializer cache, and the verified PR137 supervision archive. The repository used for immutable Git reads must contain PR172. The script does not check out or change its branch.

```sh
python scripts/analyze_r95_return_r97.py \
  --work /absolute/scratch/r97_work \
  --source-root /absolute/pinned-r95-source \
  --assets /absolute/r95-photo-cache \
  --input-archive /absolute/baomai-additional-front-pilot-r47-results.zip \
  --output /absolute/output/r95-return-r97
```

The completed audit used Python 3.12 with NumPy and OpenCV in the existing `r95_venv`. It reads cached native arrays and uses the hash-verified pure-Python scorer; it does not load a model, instantiate a criterion, reconstruct training assignments, or train. Original evaluation tensors are rebuilt from verified image bytes solely to compare their recorded input hashes.

The immutable primary is strict score greater than 0.25. The confidence sweep keeps native top300 membership and official suppression fixed. It recomputes matching at all score events and fully re-evaluates every reported operating point. No threshold or model is automatically selected or promoted.

## Verified central result

R73 one-to-one changes from **21 misses / 1 duplicate / 28 other extras** to **28 / 0 / 20**. All seven new misses are score-gate cases. The candidate recovers six at strict threshold `0.1761263906955719`, yielding **22 / 1 / 26**; recovering all seven at `0.16721613705158234` yields **21 / 1 / 29**. No candidate score event meets all three primary-control limits simultaneously. These are development sensitivity results, not independent-test validation or a deployable-threshold recommendation.
