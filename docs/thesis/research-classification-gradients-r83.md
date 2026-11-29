# Earlier cached classification objective comparison

## Recovered method and available evidence

The [replay implementation](../../scripts/replay_classification_gradients_r83.py) contains the frozen protocol for a cached comparison on the earlier reviewed-label checkpoint. It compares native binary cross-entropy, Quality Focal Loss with exponent two and varifocal-style weighting with alpha 0.75 and gamma two. Native owners, soft targets and target-sum denominators remain fixed. Both branches, empty photographs and zero/one/two-known-corner groups are retained.

This note restores the broken method link from the later [current-checkpoint diagnostic](research-classification-gradients-r84.md). The original numerical return and research note were not found in the published tree. No missing outcome is reconstructed from prose, and this replacement note makes no new empirical claim about those objective values. The newer manuscript's four-checkpoint findings are recorded separately in Section 7.18, with their recovery status explained in the [current research decision](research-next-step-r86.md).

The earlier replay uses the 137-training/20-development-photograph snapshot from the completed current-assignment audit. It needs the original archive with SHA-256 `25d109b853718a17c94131d66bb0254b4d2a790e7ab483a608c43c5a58aa206a`. The source checks every cached class logit, native foreground mask and owner before comparing derivatives. Its outputs describe local score pressure and do not establish optimizer behavior, parameter-gradient cancellation or recognition improvement.

The next prepared training comparison is the existing [native classification-strength experiment](research-classification-gain-r85.md). Its two notebooks are independent of this missing numerical return.
