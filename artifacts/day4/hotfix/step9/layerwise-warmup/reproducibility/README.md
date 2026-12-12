# Layerwise-centered warm-up diagnosis

The exact GPU runtime is preserved in `source.zip`; file hashes and the delta from Step 8 are adjacent. Commands run from the repository root. Both scenarios use the same algorithm and settings: `--method clusflot --seed 42 --rounds 5 --warmup-rounds 5 --width-centering --layerwise-centering --local-epochs 3 --batch-size 128 --optimizer sgd --lr 0.01 --sar-lambda 0.01 --alpha 0.7 --beta 0.3 --device cuda`. BatchNorm remains disabled, with momentum=0.9 and weight_decay=0.0005.

All five rounds keep canonical prefix coordinates and one shared aggregate across all 30 clients. R1 candidate clusters are diagnostic only; R5 candidates are applied after the fifth all-client aggregation. Cluster models then start as independent copies of that shared aggregate. Drift monitoring stays disabled through warm-up; zero trigger counts in this phase do not measure detector precision.

On diagnostic rounds R1/R5, the conv branch takes the raw update at the common first-layer prefix (8 output channels, 224 weight+bias coordinates). The head branch solves fresh Sparse OTA against the SAME pre-aggregation shared reference for all clients. Upload minus actual dispatched anchor is formed with the SAME plan, giving a full 256-input head update with 2,570 coordinates and zeros at unobserved weights. No extra plan is solved for the anchor.

Each branch is normalized before centering. Conv directions subtract their equal-client mean within pruning-rate groups of size >=2; singletons retain their unit direction. Head directions subtract the global equal-client mean. The two residual blocks are concatenated without normalization or a scenario-specific weight. Full-zero residual energy is assigned shares [0,0]. Residual energy can reflect signal or noise; globally translating the head block does not alter its pairwise distances or Ward differences.

These new diagnostic maps never replace prefix aggregation or transition caches. R5 independently creates fresh caches against the actual post-aggregation cluster models for R6. Expected EMD totals per scenario are [120,0,0,0,240]=360, comprising 240 diagnostic solves and 120 transition solves. The preceding Step 8 used 120 total; these are diagnostic costs, not a performance improvement claim.

Recompute the audit from repo root with the bundled script (requires NumPy and archived Step 8 logs):

```sh
python artifacts/day4/hotfix/step9/layerwise-warmup/reproducibility/clusflot_layerwise_warmup_audit.py
```

The audit compares all 150 pre/post/training client records per scenario to Step 8, recomputes candidate rotation matches/ARI and budget tables at R1/R5, and repeats the 9,999 within-rho label-distribution permutations (seed=42). No 40-round run is included.
