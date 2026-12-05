# R123 controlled private-RNG continuation probe

**Passed as an RNG-only mechanism experiment. No images, model execution or historical-run reproduction occurred.**

The probe verifies complete official Albumentations **2.0.8** source files, then compiles only `set_random_seed` and `set_random_state` from `BaseCompose` and `BasicTransform`. Minimal class scaffolds supply a fixed four-node tree. The other package code is neither imported nor executed. Version 2.0.8 is a pinned reference; the returned Colab runtime version is not known.

## Controlled result

| Controlled case | Matches uninterrupted RNG draws? |
|---|---|
| `fresh_same_seed_global_states_retained` | No |
| `restore_top_level_via_compose_setter` | No |
| `recursive_restore_independent_generators` | Yes |
| `recursive_restore_preserves_existing_aliases` | Yes |

The seed setter creates separate generator objects recursively. The composition state setter instead propagates the supplied objects to all descendants. Therefore applying only that setter to restore the root changes the default independent-generator layout in this fixture. Direct recursive restoration reproduces each saved stream and its original aliases, including a separately declared fixture with two leaves sharing generators.

The changed-graph negative check rejects an additional node before mutating generator fields. This is a fixture-specific schema check, not support for arbitrary Albumentations pipelines. All snapshots pass through JSON serialization before restoration.

## Reproduce

From the repository root, with NumPy installed:

```bash
python scripts/probe_augmentation_rng_r123.py
```

To retrieve the same official source again, add `--download-source`. Both SHA-256 and Git blob SHA-1 must match before downloaded files are used. The ordinary command is offline.

## Retained evidence

- [report.json](report.json): controls, runtime, source hashes, exact method locations, comparisons and limitations.
- [trajectories.json](trajectories.json): every synthetic Python/NumPy draw compared.
- [rng-snapshots.json](rng-snapshots.json): saved generator states and alias relationships.
- [extracted-methods.py](extracted-methods.py): four compiled methods, with AST provenance in the report.
- [manifest.json](manifest.json): output hashes.

## Official reference sources

- [composition.py](https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/core/composition.py): SHA-256 `6c0265a1c8930de8bf68cc4a05857fa8781d3d0fca573e6a2b2b36ed24790592`; Git blob `5155f74f260fcb5dc21be32bf22d09487236aa6c`.
- [transforms_interface.py](https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/core/transforms_interface.py): SHA-256 `8027dab6aa3f7d2364188e7d90aeb004c6606476477fa669f36b8f9188e20167`; Git blob `f0227bb8e0543d08eba4d2cf92db39f2d304a333`.

This result supports inspecting every transform-local RNG when reviewing checkpoint continuation. It does not identify the cause of PR200's pixel differences, certify a general checkpoint implementation, or justify changing the original pairing gate.
