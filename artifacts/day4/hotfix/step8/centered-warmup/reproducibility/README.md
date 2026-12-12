# Five-round width-centered warm-up diagnosis

Run training and audit commands from the repository root. `source.zip` contains the exact 17-file runtime sent to the Windows GPU. `source.patch` is the delta from Step 7; `source-manifest.json` records each runtime file digest.

For each of feature-static and label-static, the runner uses `--method clusflot --seed 42 --rounds 5 --warmup-rounds 5 --width-centering --local-epochs 3 --batch-size 128 --optimizer sgd --lr 0.01 --sar-lambda 0.01 --alpha 0.7 --beta 0.3 --device cuda`. BatchNorm remains disabled; SGD momentum is 0.9 and weight decay is 0.0005. The data and budget allocations match Step 7.

During all five rounds, dispatch keeps canonical prefix coordinates. Round 1 is copied directly; rounds 2–5 retain the previous alpha=0.7 fusion with the client's same-coordinate history. All 30 clients contribute to a single sample-weighted aggregate at available coordinates. Updates are measured relative to the actual dispatched model. Each raw conv1/head vector is centered by an equal-client mean within its pruning-rate group, then individually L2-normalized. Singletons retain raw vectors; zero residuals remain zero.

R1 candidate labels are diagnostic only. R5 labels are applied after the fifth all-client shared aggregation; each new cluster begins as an independent copy of that shared aggregate. Fresh per-client OT plans are then computed against the resulting cluster models for later dispatch. EMD calls are 0/0/0/0/120 in these five rounds. Drift monitoring is disabled throughout warm-up, and cost histories are cleared; zero triggers during this phase are not evidence of detector precision.

Raw centering gives an approximately zero group mean in float32. Subsequent per-client normalization can produce a nonzero group mean, and centering does not guarantee independence from width. The diagnostics retain raw/centered/unit norms and group-mean norms to expose that distinction.

Recompute reports after installing the adjacent audit scripts:

```sh
python artifacts/day4/hotfix/step8/centered-warmup/reproducibility/clusflot_centered_warmup_audit.py
```

The audit compares R1 and R5 candidate partitions, verifies actual R1–4 single-cluster operation and R5 application, and uses 9,999 within-rho permutations (seed 42) for the label-distribution association test. It requires the archived Step 7 controls and NumPy. No 40-round run is included.

Result: feature rotation matching rose from 14/30 (ARI 0.126226) to 25/30 (ARI 0.538684), but R5 cluster 2 lacks rho=0.75. Label groups cover all four budgets, while conditional p values are 0.1641 (R1) and 0.4628 (R5), both above 0.001. The specified joint acceptance gate therefore failed.
