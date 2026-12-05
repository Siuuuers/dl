# R123 original-evidence collector

This standard-library script packages **only files you explicitly select**.
It needs no GPU, model weights, dataset images, network access or extra Python
packages. It does not execute the selected source, inspect an environment,
search directories, upload files or alter originals.

Run from the repository root. Replace the example input paths with the actual
saved files. The output directory must already exist; choose a new output name.

    python scripts/collect_training_recovery_r123.py \
      --output /content/r123-original-evidence.zip \
      --file reference/consumed-batches.jsonl=/path/to/reference/consumed-batches.jsonl \
      --file candidate/consumed-batches.jsonl=/path/to/candidate/consumed-batches.jsonl \
      --file reference/receipt.json=/path/to/reference/receipt.json \
      --file reference/backup.json=/path/to/reference/backup.json \
      --file source/resume.py=/path/to/actual/executed/resume.py \
      --file source/validator-repair.diff=/path/to/saved/validator-repair.diff

Add another --file logical/name=/actual/path for each candidate receipt,
backup manifest, original progress record, execution helper, checkpoint-state
inventory, saved failure log or saved source diff that is available. Include the
actual executed source and validator before/after repair when retained. Missing
evidence is not reconstructed by this collector.

Allowed file suffixes are .py, .json, .jsonl, .jsonl.gz, .md, .patch, .diff and .txt.
Both the logical name and original filename must have the same allowed suffix.
For an already compressed original trace, use a logical name ending in
.jsonl.gz; its compressed bytes are preserved exactly. Weights, images,
notebooks, NPZ files and other archives are excluded by the suffix checks.
Exported notebook code can be selected as an existing .py file.

The ZIP includes the originals plus manifest.json, recording logical names,
byte counts, SHA-256 hashes and the collector's source hash. Local input paths
are not added to the manifest. Existing file contents, including any paths
already inside them, remain unchanged. Every packaged member is reread and
verified against its byte count and hash.

Unsafe paths, duplicate names, file/directory name conflicts and an existing
output are refused. The collector does not authenticate the execution source,
prove checkpoint equivalence, validate a repair or run the trace comparison.
Keep the ZIP local until you choose how to share it.

The bounded packaging checks use synthetic software files only:

    python scripts/collect_training_recovery_r123.py --self-test

They cover unsafe and duplicate names, reserved-manifest and file/directory
conflicts, disallowed types, output-overwrite protection, exact packaged bytes
and unchanged original files. They are not training experiments.
