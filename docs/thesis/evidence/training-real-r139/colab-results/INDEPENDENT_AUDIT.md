# Independent audit of the R139 Colab pilot return

This supplement audits the original PR217 diagnostics archive. The original ZIP and delivery record remain the producer evidence. The two JSON reports and their reproducible scripts are independent post-return checks; they contain no new recognition result.

## Lineage

| Item | Identity |
|---|---|
| Return PR | [Siuuuers/dl #217](https://github.com/Siuuuers/dl/pull/217) |
| Return commit | `edef061fcf7ef9a8d7b877f108898872a0e4f46e` |
| Executed R139 source | `ecac5cb40ffa6524807f665dabad4ed68c555c91` |
| Original ZIP bytes | 2,468,313 |
| Original ZIP SHA-256 | `158ac09f978e5dd7c512821fc85c9454d8af2ca457e48c76e6b7b114dc448076` |
| Pinned native version | Ultralytics 8.4.182 |

## Results

`colab-return-audit.json` passes **30,127 assertions** over source and label bytes, four receipts, all 144 consumed batches, 568 image presentations, exact paired input/target hashes, stochastic controls, optimizer-index arithmetic and archived backup-index bindings. Its tables include all source-known → final-known/dropped transitions and exact changed source-row identities.

| Run | Source rows | Retained rows | Dropped rows | Final known corners |
|---|---:|---:|---:|---:|
| CPU reference | 3,998 | 3,962 | 36 | 7,186 |
| CPU candidate | 4,031 | 3,995 | 36 | 7,242 |
| GPU reference | 3,998 | 3,955 | 43 | 7,149 |
| GPU candidate | 4,031 | 3,988 | 43 | 7,205 |

`affine-retention-replay.json` passes **5,594 assertions**. Pure NumPy geometry from the authenticated native source exactly reproduces every retained/dropped mask and affine/final corner-visibility mask. Normalized native random draws match between CPU and GPU for all 142 slots in each arm.

There are 31 common drops, five CPU-only drops through the fixed greater-than-two-pixel width/height gate, and twelve GPU-only drops through boundary clipping. A label-only intervention holds GPU inputs and normalized draws fixed while changing its output canvas from 1280 × 736 to 1280 × 768, matching the CPU relative canvas. All twelve GPU-only drops then survive. Applying an eight-pixel gate on that canvas reproduces CPU masks on all affected images. These measurements explain target-filter mechanics; they do not measure gradients or recognition effects.

The new photograph retains all 43 rows and 76 known corners in both pilots. It contains ten one-known and 33 two-known source rows, no zero-known source row and no source box with shorter side at most twelve pixels. It replaces one old photograph in a fixed 142-image pass rather than expanding the consumed pass to 143 images.

## Reproduce from the repository root

The first script needs Python's standard library only. `--repo` is optional; providing it additionally checks the frozen source files against the checkout.

```bash
python -B docs/thesis/evidence/training-real-r139/colab-results/audit_colab_return_r140.py \
  --archive docs/thesis/evidence/training-real-r139/colab-results/baomai-training-real-r139-diagnostics.zip \
  --delivery docs/thesis/evidence/training-real-r139/colab-results/delivery.json \
  --repo . \
  --output /tmp/colab-return-audit.json
```

The geometry replay additionally imports NumPy and reads, but does not install or import, the [official pinned wheel](https://files.pythonhosted.org/packages/a5/38/53c3c731a51dc0d27658518d5f0370a052b1328347079cec8c395da7f398/ultralytics-8.4.182-py3-none-any.whl). Its SHA-256 must be `11b90b26fa30f878807b0b8c4ed1870eb3c54e7e876a17a936bd92065a7e743b`. The script verifies this and the relevant native-source hashes before extracting only four inspected pure NumPy functions. The recorded replay used NumPy 2.3.5; Colab recorded 2.4.6. Exact mask agreement was measured, rather than assuming runtime equivalence.

```bash
python -B docs/thesis/evidence/training-real-r139/colab-results/replay_affine_retention_r140.py \
  --archive docs/thesis/evidence/training-real-r139/colab-results/baomai-training-real-r139-diagnostics.zip \
  --wheel /path/to/ultralytics-8.4.182-py3-none-any.whl \
  --output /tmp/affine-retention-replay.json
```

The audit scripts load no original pixels or model, make zero model forwards and perform zero optimizer updates. They do not modify the original archive, training recipe or application settings. The derivative JSON reports contain no host paths or private Drive identifiers.

## What the return establishes

The GPU receipts record Tesla T4 execution at input size 1280, batch four, 36 training forwards and thirteen optimizer updates per arm, with 5,325,292,544 bytes peak allocated CUDA memory. The first-pass timing extrapolates to about 6.275 hours for the full pair, with ordinary setup and runtime uncertainty.

The archive contains indexed backup records whose trace/source hashes can be checked. It contains no checkpoint bytes or backup-generation manifests, so current Drive checkpoint contents are not independently verified. It also contains no full 200-pass training outcome or fixed-threshold recognition evaluation. CSV pilot monitor metrics must not be reported as a new miss/extra result.

The supported next step is the already fixed fresh full pair. Exact partial continuation is a separate implementation question. Source-retention differences are shared within each pair and do not justify altering its locked treatment. See `audit-findings.md` for the complete interpretation, transition tables and limitations.
