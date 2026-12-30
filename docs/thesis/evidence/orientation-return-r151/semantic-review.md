# R151 independent semantic review

Date: 2026-12-31 (Asia/Hong_Kong).

## Conclusion and scope

No blocking semantic or mathematical issue was found in the reviewed R151 analysis. A separate assistant reviewer compared the frozen diagnostic protocol and implementation with the existing R150 exporter, coordinate mapping, selection stages and scoring code. This was a source-level review plus an independent exhaustive check of the maximum-matching routine. It was not an independent replay of the private decoder archive, an independent implementation of the full scorer, or a detector/training rerun.

The review used no model loading or detector forwards. The matching check used only the Python standard library and the extracted matching function; it wrote no files. Successful execution of the analysis's archive authentication, exact coordinate checks and score-replay assertions is separate evidence and must be reported as such.

## Exact reviewed bindings

The analysis script reviewed here has SHA256 `232c02f6bf276bb67acc7f2d1c14b94625eeae5c499a0861061a6bce321c4317`.

The frozen protocol has SHA256 `df3d73c6da4ae6566e524794b0ba660bff81d0503c2c8b16c2a35fbaa393b081`.

| Reviewed file | SHA256 |
| --- | --- |
| `scripts/analyze_orientation_return_r151.py` | `232c02f6bf276bb67acc7f2d1c14b94625eeae5c499a0861061a6bce321c4317` |
| `docs/thesis/evidence/orientation-return-r151/protocol.json` | `df3d73c6da4ae6566e524794b0ba660bff81d0503c2c8b16c2a35fbaa393b081` |
| `scripts/export_orientation_training_r150.py` | `2e5f36281ed12c30d2db3e506a1df0c51ba8a3d69f5db1f2fe5111b904d97b00` |
| `scripts/run_current_heads_r75.py` | `94495bb7ddb9f987b643fc742a751465a966cd595722ac9eec2bdb8cd58b918f` |
| `scripts/run_one2one_background_r94.py` | `ecb483239173ef8d3c46cd8e5a1e7efa3d03134f57ac21dbaa5b82d809099033` |
| `scripts/export_head_selector_r142.py` | `fc11cf18c68776c26e5f5a944b00782f1064b561cf7bf7dcba2b36ddbf074d8b` |
| `scripts/census_detector_holdout_r144.py` | `39f034ea07bd4c6006d8789d60dcbe116e40a75042f534f99ccbfc2ada5173bb` |
| `scripts/analyze_holdout_return_r145.py` | `5ac7b8420c65d2796aef10eebf1c196d13ce615385725933820bf716b4f9d03c` |
| `scripts/pose_scoring.py` | `04e5cdbef26df978707d0b6e4b82f05471b6012845f7986b9c05c71644ec0018` |

These bindings identify the reviewed versions. The review does not automatically apply to later code changes.

## Semantic checks

1. **Nested support versus greedy ownership.** The diagnostic uses nested sets of eligible anchors. It does not assume that the official score-ordered greedy match identities are monotone between stages. Each official miss is assigned to the first stage lacking an adequate box; `final_assignment` means final support exists but the fixed scorer leaves that reference unmatched. These are support bottlenecks, not promised recoveries or isolated causal effects.

2. **Maximum matching.** The matching routine uses one reference and one anchor per edge in the witness. Only cardinalities are compared between stages. The implementation checks that a nested stage cannot increase maximum capacity and that official final true positives cannot exceed final capacity. It does not present the reference-aware witness as an inference policy.

3. **Branch-specific coordinates.** The primary head's decoded boxes are treated as `xyxy`; the alternate head's boxes are converted from `xywh`. The code preserves FP32 operations, subtracts eight pixels from vertical coordinates, and clips to the original image bounds. Exact comparisons against saved native, final and retained primary-pool records are implemented. Source inspection verifies the intended mapping; the actual equality results belong to the execution receipt.

4. **Selection stages.** The alternate native stage represents the existing low-floor NMS and maximum-output selection followed by the strict confidence cutoff above 0.25. The primary stage retains the existing top-300 selection and cutoff. Invalid mapped geometry cannot provide reference support, but invalid final outputs remain extras under the official scorer.

5. **Extra partition.** The classes are invalid geometry, duplicate, valid zero-overlap other extra, and valid positive-overlap other extra below the matching threshold. For the fixed greedy scorer and single class, an unmatched valid output with adequate overlap must be a duplicate: if an eligible reference were still unmatched when that output was considered, the scorer would have matched it. The script checks partition totals against the official extras and duplicate counts. An overlap relation is not a semantic object/background classification.

6. **Corner and group joins.** Paired corner comparisons use the same reference endpoint in both arms. Unknown endpoints remain excluded, and predicted availability retains the existing confidence and image-bound rules. Complete-pair 5/10-pixel checkpoints remain descriptive secondary measures. The dominant subgroup remains fixed by its predeclared image hash; the other 29 photographs remain in the comparison. Cross-model anchor numbers are not treated as physical identity.

## Independent exhaustive matching check

The check enumerated every adjacency matrix for three references and four anchors: `2 ** (3 * 4) = 4096` graphs. For each graph, a separate brute-force procedure recursively enumerated leaving a reference unmatched or assigning it to any unused adjacent anchor. The largest enumerated cardinality was compared with the implementation's result. Each returned witness was also checked for unique references, unique anchors, and valid graph edges.

All 4,096 cardinalities and witnesses passed. This is a complete check over the stated finite family, not a proof for arbitrarily large graphs and not a replacement for validation on the saved arrays. The fixture includes empty graphs, competing references, alternatives requiring reassignment, and graphs with more anchors than references. It does not test archive I/O, floating-point overlap calculation, or the native suppression implementation.

The following reproduces the check from the repository root without importing a detector runtime or writing Python bytecode:

```bash
python -B - <<'PY'
import ast
from pathlib import Path

source = Path('scripts/analyze_orientation_return_r151.py').read_text()
node = next(x for x in ast.parse(source).body
            if isinstance(x, ast.FunctionDef) and x.name == 'maximum_matching')
namespace = {}
exec(compile(ast.Module(body=[node], type_ignores=[]), '<matching-audit>', 'exec'), namespace)
implementation = namespace['maximum_matching']

def exhaustive(edges, reference=0, used=frozenset()):
    if reference == len(edges):
        return 0
    alternatives = [exhaustive(edges, reference + 1, used)]
    for anchor in edges[reference]:
        if anchor not in used:
            alternatives.append(1 + exhaustive(edges, reference + 1, used | {anchor}))
    return max(alternatives)

for bits in range(1 << 12):
    edges = {r: [a for a in range(4) if bits & (1 << (r * 4 + a))]
             for r in range(3)}
    result = implementation(edges)
    assert len(result) == exhaustive(edges)
    assert len({r for r, _ in result}) == len(result) == len({a for _, a in result})
    assert all(a in edges[r] for r, a in result)
print('Passed all 4096 graphs; no files written or model imports.')
PY
```

## Limits on interpretation

The review does not establish annotation completeness, diagnose a biological or physical cause for an extra, validate deployment performance, or create independent-recording evidence. It does not determine whether rotation-induced target ambiguity, training-view balance, data coverage or another mechanism caused the R150 tradeoff. A correct saved-output decomposition can distinguish where support is lost while leaving those causal questions unresolved.
