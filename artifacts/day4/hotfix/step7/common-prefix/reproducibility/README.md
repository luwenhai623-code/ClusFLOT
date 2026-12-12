# Reproduce the one-round diagnosis

Run commands from the repository root. The two training commands and verified source/ZIP hashes are recorded in `provenance.json`. `source.zip` contains the exact 17 runtime Python files used on the GPU. `source.patch` compares them with the preceding Sparse OTA runtime.

The diagnostic changes both the visual warm-up channel initialization (L1 selection to prefix slicing) and the embedding (aligned classifier to raw conv1/classifier common prefixes). Other experiment settings are unchanged. HAR keeps its existing L1 initialization.

Recompute the integrity checks and statistics against the archived Step 6 controls:

```sh
python artifacts/day4/hotfix/step7/common-prefix/reproducibility/clusflot_common_prefix_audit.py --source-zip artifacts/day4/hotfix/step7/common-prefix/reproducibility/source.zip --write
```

The audit uses the two bundled helper scripts, NumPy and archived Step 6 logs. The label test uses 9,999 permutations of cluster assignments within each pruning-rate stratum, seed 42. It preserves the observed cluster-by-rho contingency. The reported p value is a one-sided association test, not evidence of independence from pruning rate.

Both experiments stopped at Round 1. Feature-domain grouping and four-rate coverage failed; label-distribution association remained significant. No 40-round continuation was run.
