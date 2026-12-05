# R124: seed metadata and the first native guard

**Passed within a synthetic generator fixture. No images, model execution, private
serializer or historical-runtime reproduction occurred.**

This probe verifies the complete pinned Ultralytics `data/augment.py` hash, extracts
the exact seed-guard `if` from `Albumentations.__call__`, and executes that guard
before each synthetic draw. A disclosed stub supplies `torch.initial_seed()=47`;
Torch and the rest of the wrapper/image pipeline are not imported or executed.
The four Albumentations 2.0.8 seed/state methods, fixed four-node trees, JSON state
round trip and generator-alias restoration come from the authenticated R123 probe.

## Controlled cases

| Case | Matches uninterrupted draws and final state? |
|---|---|
| Saved positions restored, seed metadata then set to `None` | No: the first native guard reseeds |
| Saved positions restored, then `set_random_seed(47)` called | No: the setter overwrites those positions |
| Matching marker and saved positions restored | Yes: every subsequent guard leaves state intact |
| Public adapter initializes the marker before the restore callback | Yes: all eight continuation calls and final aliases match |

Every case runs with independent generators and with a declared pair of shared
leaf generators. The missing-marker fault is explicitly injected without drawing:
private positions and aliases first match the saved checkpoint, while metadata
does not. Thus the first guard's reset is isolated. The shared-generator negative
control also detects aliases lost through recursive reseeding. Positive cases
compare all private state, metadata and aliases after eight guard/draw calls.

The adapter rejection checks cover a wrong process seed before any mutation, a
callback changing the process seed, and a callback changing the root marker.
Rejected continuations never reach the guard. After a callback failure the caller
must discard/stop the partial restoration; the adapter does not roll it back.

R123's earlier positive fixture created both trees with marker 47 and checked it
in its graph schema. It did not run this native guard or test an unset marker.
The present fixture adds that missing integration case without revising the scope
of the earlier RNG-only result.

## Reproduce

With NumPy installed and the exact native source saved outside the repository:

```bash
python scripts/probe_resume_seed_marker_r124.py --native-augment /path/to/ultralytics/data/augment.py
python scripts/probe_resume_seed_marker_r124.py --native-augment /path/to/ultralytics/data/augment.py --check
```

The default Albumentations source directory is the existing R123 `rng-probe/sources`.
Override it with `--source-dir` when needed. `--download-native-augment` explicitly
downloads the native file to the supplied external path and verifies its SHA256
before use; the ordinary command is offline. Full native source is not vendored.

`report.json` contains source pins, source line/AST identity, every before/after
guard digest, root seed marker, alias-pattern hash, comparison and rejection. Full
alias layouts are recorded at the saved boundary and restore setup. `trajectories.json`
retains every synthetic draw. `extracted-guard.py` shows the executed guard and
`manifest.json` hashes these outputs.

The adapter must run after reconstruction of the final transform graph and
restoration/verification of the captured global process RNG. Its callback must
restore every saved private generator and its aliases. Do not rebuild the graph
or reseed after that callback. These conditions still require the actual same-arm
cassette continuation test; this fixture supplies no recognition result and does
not validate the historical paired training contrast.
