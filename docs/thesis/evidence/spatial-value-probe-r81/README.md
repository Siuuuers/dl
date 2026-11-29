# Fixed selective value-curve protocol

Prepared and executed 29 November 2026, Asia/Hong_Kong.

This directory preserves the protocol and source checks fixed before new model outcomes. The [completed return](../spatial-value-probe-r81-return/README.md) contains the actual 480-call result, exact notebook execution and independent replay. The comparison supports retaining the original image values.

## Source and treatments

Published source is `f67e638fb26a7df240e733ab276b432d11fb5617`. The [driver](../../../../scripts/run_spatial_value_probe_r81.py) has SHA-256 `25910597c5d078ed985a53737fa02e462bc4e8d24376b5bbbb1965ae50e3d99e`. The [four-cell notebook](../../../../notebooks/baomai_spatial_value_probe_r81.ipynb) pins that immutable source.

The [protocol](protocol.json) fixes identity, global curve and local curve on each original 1280 by 720 image. Normalize uint8 BGR to float64 values in [0,1], and set `V=max(B,G,R)`. The local map is `L=GaussianBlur(V)` with a 193 by 193 kernel, sigma 32 and `BORDER_REFLECT_101`. Set `u=clip((0.75-L)/0.50,0,1)` and `m=3u²−2u³`. For each channel, output `J=I[1+0.5m(1−V)]`. The global recipe sets `m=1`. Final conversion is nearest-even `rint(255J)` to uint8. Identity bypasses floating-point reconstruction and makes an exact independent contiguous copy.

The gain lies between 1 and 1.5. The continuous maximum-channel increment is at most 0.125, with no output clipping. Black pixels and pixels whose maximum channel equals one remain unchanged. A common gain preserves encoded channel ratios before quantization, rather than establishing physical chromaticity. Only the weight map is spatially smoothed. There is no image crop, geometric warp or target-mask input.

The local and global recipes differ in total adjustment strength as well as placement. This experiment compares the complete fixed recipes, not the isolated causal effect of spatial selection. The image-derived mask is not a physical illumination map or cassette segmentation.

## Controls and pre-inference checks

All 160 unchanged-image calls run before the 320 altered-image calls. The unchanged R78 baseline gates require exact discrete decisions and the original coordinate, probability and endpoint-error tolerances. A failed control blocks all treatments. The driver uses the unchanged historical preparation, source checks and scoring with an explicit identity-key adapter. No historical code or tolerance was changed.

The [focused source checks](prepublication-validation.json) cover seven transform and interface properties without loading a model. The [independent source receipt](independent-source-validation.json) binds 99 source dependencies and independently reconstructs all 60 uint8 image arrays using an explicit Gaussian kernel and separable NumPy convolution. Every array matches exactly. Its [standalone verifier](verify-independent-source.py) also checks call order, notebook cells, sparse source acquisition, unchanged scoring and label-free mask construction.

The completed execution uses the same parameters without outcome-driven tuning. The pre-inference preview and its review receipt are preserved with the return. Neither a learned enhancement network nor new detector training is part of this comparison.
