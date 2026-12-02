# Independent annotation-release audit

**Passed. No model was loaded or executed, and no optimizer was created.**

All 142 baseline TRAIN label files were checked against the actual R104 staging hashes. Exactly two overlay files differ. Every unchanged row in those files remains byte-identical, and the two retained edits change only normalized centre-x and width. Independent decimal arithmetic confirms xmax 720 px for new_000041/R009 and xmin 595 px for the retained old new_000114/R008, preserving their other boundaries exactly. The removed old R007 has no known corners. Historical row identities were reconstructed independently, including the subsequent row shift.

| Quantity | Control | Candidate |
|---|---:|---:|
| TRAIN images | 142 | 142 |
| Front rows | 3999 | 3998 |
| Known corners | 7259 | 7259 |
| Unknown corner slots | 739 | 737 |
| Complete-corner fronts | 3397 | 3397 |
| One-known-corner fronts | 465 | 465 |
| Zero-known-corner fronts | 137 | 136 |
| Empty images | 13 | 13 |

All retained known and unavailable corner tokens remain byte-identical. The two absent unknown slots belong solely to the removed cap-as-instance row; no retained corner was inferred or removed.

The pinned native YOLODataset independently parsed and consumed both source photographs for control and candidate labels. It preserved all rows and exact float32 class, box and keypoint arrays; deterministic 1280-square letterboxing preserved known-corner coordinates and visibility flags within normal float32 arithmetic. The source images, manifest and candidate files remained unchanged. This loader check does not reproduce stochastic training augmentation and supplies no recognition result.
