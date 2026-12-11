# Reproduce the final CIFAR audit

Python 3.10+ standard library is sufficient. No PyTorch, GPU, dataset download,
training checkout, or earlier diagnostic archive is required for this audit.
Keep the final archive's 15 result directories and `reproducibility/` metadata
under `artifacts/day4/final-cifar/`.

```sh
python scripts/day4_final_cifar_report.py \
  --runs artifacts/day4/final-cifar \
  --output artifacts/day4/final-cifar/report
```

The audit validates all 600 logical rounds / 18,000 client records, detector
state and EMD counts, common training protocol, communication/FLOPs formulas,
shared feature prefix, and source/archive/execution provenance. It writes
`summary.csv`, `summary.json`, `r40_by_rho.csv`, `system_savings.csv`,
`integrity.json`, and `report.md` only after every check passes. It does not
require any method to win an accuracy or speed comparison.

Optionally add the compact historical reference to verify the final ClusFLOT
feature-drift run exactly replays Step 15's non-timing outputs:

```sh
python scripts/day4_final_cifar_report.py \
  --runs artifacts/day4/final-cifar \
  --output artifacts/day4/final-cifar/report \
  --reference-fixture scripts/fixtures/day4_step15_reference.json
```

The fixture contains canonical hashes and the historical 6/9 detection,
5/7 target-arrival, zero incorrect-departure diagnostic. It contains no
training data and does not replace the 15 new cells. `--step15` can instead
point to the full historical archive, but neither historical option is needed
for the primary final audit.

Unit checks:

```sh
python -m unittest tests.test_final_cifar_report -v
```

`tests/test_feature_pair_protocol.py` additionally validates all five methods'
paired and independent training semantics on a small CPU model; it requires
the project's training dependencies. The paired execution has 500 physical
rounds / 15,000 client trainings because feature R1–20 is shared per method.
Its prefix wall times are one observation reused in both logical scenarios.
