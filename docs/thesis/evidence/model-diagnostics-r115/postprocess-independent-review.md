# Independent scalar review of the two R115 suppression alternatives

**Passed.** The independent checker reproduces all 40 baseline and 80 alternative image comparisons, every retained anchor and prediction field, all decay/suppression events, all reference-level cases, detection/corner measurements and gain/loss identities. It uses a separately implemented scalar area/union calculation and selection loop; it never imports the production suppressor or a model library. The matching/corner arithmetic is copied from the prior independent R114 verifier, whose source hash is retained.

The checker compares 125,796 numeric values and 47,336 non-numeric values. Maximum absolute numeric difference is 4.440892098500626e-16; the tolerance is 1e-12 absolute/relative. Integer counts, identities, ordering and statuses agree exactly. There are no exact DIoU 0.50 boundary ties or maximum-score selection ties in the executed loops. Gaussian selection changes relative to the original-score order occur 423 times in the fresh control and 425 times in the candidate, confirming that dynamic re-ranking matters in these pools.

| Policy | Checkpoint | Input proposals | Retained | Discarded | Recorded events |
| --- | --- | ---: | ---: | ---: | ---: |
| Gaussian sigma 0.5 | Fresh control | 776 | 666 | 110 | 941 |
| Gaussian sigma 0.5 | Corrected-label candidate | 771 | 664 | 107 | 915 |
| DIoU epsilon 0.5 | Fresh control | 776 | 677 | 99 | 99 |
| DIoU epsilon 0.5 | Corrected-label candidate | 771 | 674 | 97 | 97 |

Every input proposal is retained or discarded exactly once. Gaussian events are score updates, so their count need not equal discarded count. Original box/corner fields are preserved; the Gaussian score changes are checked separately. The exact protocol hash is `64c5400be68f7099efea9445f10fa9144576ff28f2436e5634394bcb58c35fdd`.

## Findings

For the candidate, existing 10 misses / 0 duplicates / 15 other extras becomes 12/0/10 with Gaussian Soft-NMS and 10/2/16 with DIoU. Gaussian has no detection gains and loses image 10/R032 and image 88/R043. DIoU changes no detected identity. The fresh control likewise changes 11/3/18 to 13/0/13 and 11/4/18. Complete-pair 5 px and 10 px counts are unchanged in every contrast. The two proposed substitutions therefore do not improve the full error vector; preserve the existing hard suppression rule.

The R001 pair is independently checked from its original clipped input boxes. Its distance penalty is too small to escape DIoU 0.50; the useful proposal's final Gaussian score is below 0.25. Both decays and intervening selections are included, not only a pairwise illustration.

These are fixed saved-output results on reused development images. The review introduces zero new settings, model loads, forward calls, gradients or optimizer updates. It verifies the returned experiment; it does not claim that every possible suppression algorithm fails.

## Reproduce

The checker accepts explicit paths and was run from `/tmp`, demonstrating independence from the launch directory:

```bash
python scripts/review_postprocessing_r115.py \
  --repo /path/to/reviewed/repository \
  --evidence /path/to/recovered/R113/archive \
  --analysis /path/to/completed/R115/postprocess \
  --output /path/to/independent-review
```

`--analysis` contains `postprocess-summary.json` and `postprocess-details.json.gz`. The repository contains the frozen protocol and reviewed source; the archive contains the hash-verified native predictions and R111 references. [postprocess-independent-review.json](postprocess-independent-review.json) retains input/result hashes, all per-image accounting, full measurements and the checker identity. [review_postprocessing_r115.py](../../../../scripts/review_postprocessing_r115.py) is self-contained and uses only the Python standard library.
