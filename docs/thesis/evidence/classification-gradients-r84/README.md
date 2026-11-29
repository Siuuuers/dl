# Prepared current-checkpoint assignment and score-gradient diagnostic

**Full run status: prepared, not executed.** No 628-image result is present or claimed.

- [Research and use guide](../../research-classification-gradients-r84.md)
- [Fixed protocol](protocol.json)
- [R82-bound selectors](selectors.json)
- [Four-cell CPU notebook](../../../../notebooks/baomai_classification_gradients_r84.ipynb)
- [Thin diagnostic driver](../../../../scripts/diagnose_classification_gradients_r84.py)
- [Notebook builder](../../../../scripts/build_classification_gradients_r84_notebook.py)

The driver reuses the R74 native observer and R83 analytic objectives. It freezes the same 137 training and 20 development images per current checkpoint. Both branches share each forward. Training and development summaries stay separate, with no optimizer and no automatic model promotion.

The authoring notebook must be rebuilt with `build_classification_gradients_r84_notebook.py --source-commit <published-40-character-commit> --output notebooks/baomai_classification_gradients_r84.ipynb` after source publication. The builder verifies that every source/dependency/protocol/selector byte matches that commit. Its unpinned template refuses to execute.
