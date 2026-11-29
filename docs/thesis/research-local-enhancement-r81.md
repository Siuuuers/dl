# Selective enhancement of dark neighborhoods

29 November 2026, Asia/Hong_Kong.

**Status: completed and independently verified.** All 480 fixed CPU inference calls completed, including 160 identity controls before 320 treatment calls. Neither enhancement recipe met the joint improvement rule. The established full-image detector continues to use original image values. See the [returned results](evidence/spatial-value-probe-r81-return/summary.json) and [independent replay](evidence/spatial-value-probe-r81-return/independent-validation.json).

## 1. Question and camera context

Can a bounded tone curve applied preferentially to dark neighborhoods improve front coverage and corner accuracy without increasing duplicate or other extra predictions? This diagnostic compares complete global and local recipes. Their aggregate enhancement strengths also differ, so it does not isolate spatial placement alone.

The user confirms that the camera is attached to and moves with the robotic arm. This does not establish changing camera roll, motion blur during exposure, or a particular range of viewing angles. A permanent bottom-of-image mask needs additional evidence. Scene shadows and objects need not remain at fixed image coordinates as the camera moves. A camera-relative shading pattern could remain stable, but that is a separate hypothesis. The tested mask depends on each image's pixels, not its row number.

The light's mounting, capture timing and exposure-control policy remain relevant operating details. The [completed spatial audit](evidence/spatial-brightness-r81/findings.md) found darker whole lower thirds in only 7/20 photographs, while 20 ever-missed fronts occupied upper, middle and lower thirds in counts 3, 10 and 7. These observations do not identify a common lighting cause.

## 2. Prior evidence and source limits

The [completed R53 comparison](r53-results.md) already tested fixed Lab-L CLAHE. Under its R50 reference, misses/extras/duplicates changed from 15/84/13 to 14/85/22, while five-pixel complete pairs fell from 566/583 to 564/583. This checkpoint-specific tradeoff does not support presenting CLAHE as an untried remedy. The completed [R78 intensity probe](intensity-probe-r78.md) separately tested encoded-value gains 0.8, 1.0 and 1.2. Neither experiment establishes the result of the new curve or its spatial mask.

LIME [1] initializes an illumination estimate using maximum RGB values, then refines it with a structure prior. It also discusses noise revealed by enhancement. A Gaussian average below is only a brightness proxy, not LIME's optimized illumination map. A dark material and weak illumination can produce similar pixel values. No calibrated illumination measurement or causal diagnosis follows from the mask.

Zero-DCE [2] uses the curve \(z+\alpha z(1-z)\) with parameters estimated by a trained network. Zero-reference describes the absence of enhancement target images, not the absence of training. The present diagnostic adapts the quadratic curve to a fixed common RGB gain. It does not run Zero-DCE, reproduce LIME, add a learned enhancer, or use their recognition results as cassette evidence.

CLAHE modifies local histograms and interpolates their mappings. Contrast limiting addresses excessive amplification but does not identify the physical cause of darkness [3]. It is not an additional arm here.

## 3. Exact fixed transformation

Let \(I_c(x)\in[0,1]\) be an original decoded 8-bit channel value divided by 255. These are encoded RGB values, not linear radiance. Channel ordering may be BGR in memory because the maximum and common gain are invariant to that ordering.

\[
V(x)=\max_c I_c(x),\qquad L(x)=(G_{32}*V)(x).
\]

Only the proxy is smoothed. The RGB image is not blurred. Use a normalized separable Gaussian kernel of size \(193\times193\), with \(\sigma_x=\sigma_y=32\) original-image pixels and `BORDER_REFLECT_101`.

\[
u(x)=\operatorname{clip}\left(\frac{0.75-L(x)}{0.50},0,1\right),
\qquad m(x)=3u(x)^2-2u(x)^3.
\]

The mask equals one where \(L\le0.25\), zero where \(L\ge0.75\), and changes smoothly between them. It selects dark neighborhoods, not only dark individual pixels.

\[
a=0.5,\qquad g(x)=1+a\,m(x)[1-V(x)],
\qquad J_c(x)=g(x)I_c(x).
\]

Equivalently, with \(E_c=I_c[1+a(1-V)]\),

\[
J_c=(1-m)I_c+mE_c.
\]

This blends the original pixel with the global-curve output at the same coordinate. A bright pixel in a dark neighborhood can still change, with its lift reduced by \(1-V\). Pixels with \(m=0\) remain unchanged. All-black and all-white pixels remain unchanged.

The common gain preserves encoded RGB ratios before quantization. It does not establish preservation of physical chromaticity. Image dimensions and coordinates remain unchanged, while the detector's predictions can still move in response to altered appearance.

Since \(0\le m,V\le1\), \(1\le g\le1.5\). The maximum output channel obeys

\[
V'=V+a\,mV(1-V),\qquad
0\le V'-V\le a/4=0.125,
\]

and, because \(a\le1\),

\[
V'\le V+V(1-V)=1-(1-V)^2\le1.
\]

Thus clipping is not needed to define the mathematical transform. Use float64 arithmetic and one final NumPy round-to-nearest-even conversion of \(255J\) to uint8. Record any numerical range guard separately from actual out-of-range values. The identity arm bypasses floating-point processing and returns an exact pixel copy.

For fixed \(m\), \(\partial V'/\partial V=1+am(1-2V)\ge0.5\). Spatially varying masks do not give a global guarantee about neighboring-pixel order or contrast. Smooth masking can also spread a response across a sharp scene boundary. Bounded gain neither denoises the image nor recovers unobserved corners.

All constants are fixed engineering choices for this diagnostic, not literature-derived optima. Gaussian size, sigmas and boundary handling are explicit for reproducibility [4].

## 4. Fixed comparison and execution gate

| Arm | Mapping | Question |
| --- | --- | --- |
| Identity | Exact original uint8 copy | Does the current runner reproduce the unchanged baseline? |
| Global curve | Same curve, with \(m=1\) everywhere | What changes when the bounded tone curve is applied? |
| Local curve | Same curve and coefficient, with the specified mask | What changes under the complete spatially weighted recipe? |

The run used the same 20 development photographs and four fixed checkpoints as the completed intensity study, with original and horizontally reflected inference views: \(20\times4\times2\times3=480\) model calls. All 160 identity controls passed before any of the 320 nonidentity calls. Discrete decisions matched the archived results exactly, and continuous differences stayed within the fixed numerical tolerances. The CPU outputs were not bit-identical to the archived GPU JSON.

Transform each original raster once, then construct the reflected view from that transformed raster. Freeze checkpoint hashes, image hashes, input size, runtime, confidence and NMS settings, view combination, reference files and evaluation code. Pin the OpenCV version and numerical conventions. Masks use image pixels only, never reference boxes, known misses or predictions. No parameter search, training, annotation change or additional filter is part of this protocol.

Record original, proxy, mask and transformed-raster identities, mask coverage, gain statistics, changed-pixel fractions and numerical saturation checks. Keep original/mask/output panels for inspecting boundary changes and altered background texture. Those panels do not replace detector evaluation.

## 5. Results and joint interpretation

The independent replay verified 96 outcome summaries, 63,408 case states, 64 change groups, all 60 transformed pixel arrays and four executed notebook cells. [Table 16 in the report](report.md#715-spatial-brightness-and-selective-enhancement) gives all 12 primary two-view rows with 658 reference fronts and 583 eligible complete pairs.

For seed 46 with native decay, local enhancement recovered two partial fronts without losing another, but extras rose 51 to 54, duplicates 15 to 16, and five-pixel successes fell 573 to 570. The other three checkpoints did not repeat that coverage gain. Local enhancement retained all 583 ten-pixel successes in every checkpoint. Global enhancement lost the same thin complete front in all four, leaving 582/583, despite applying no hard clipping. These retained-output transitions do not locate the detector-stage cause.

The local recipe changed 85.67% to almost 100% of image pixels, with a median of 97.67%. It varied strength over most of the image, rather than selecting a small region. Its mask also reduced aggregate enhancement strength relative to the global recipe. All eight checkpoint/treatment comparisons failed the fixed joint rule: no worsening of misses, extras, duplicates or either corner-success count, with at least one improvement. Original image values are retained. Reused photographs and related checkpoints limit generalization; neither improved appearance nor this negative result settles every possible local-enhancement method.

## Sources

[1] X. Guo, Y. Li, and H. Ling, “LIME: Low-light image enhancement via illumination map estimation,” *IEEE Trans. Image Process.*, vol. 26, no. 2, pp. 982–993, 2017, doi: 10.1109/TIP.2016.2639450. [Author-hosted accepted manuscript](https://www3.cs.stonybrook.edu/~hling/publication/LIME-tip.pdf) and [bibliographic metadata](https://pubmed.ncbi.nlm.nih.gov/28113318/).

[2] C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, and R. Cong, “Zero-reference deep curve estimation for low-light image enhancement,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 1780–1789. [Official proceedings paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf).

[3] OpenCV, “Histograms - 2: Histogram Equalization,” official documentation, accessed 29 November 2026. [CLAHE mechanism and noise discussion](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html).

[4] OpenCV, “Image Filtering,” official documentation, accessed 29 November 2026. [GaussianBlur parameter and border definitions](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html).
