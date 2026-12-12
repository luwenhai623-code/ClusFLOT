# Raw bias and RMS-matched conv warm-up diagnosis

The exact GPU runtime is in `source.zip`, with per-file hashes and a delta from Step 9. Both scenarios use identical algorithm flags: `--method clusflot --seed 42 --rounds 5 --warmup-rounds 5 --width-centering --bias-rms-embedding --local-epochs 3 --batch-size 128 --optimizer sgd --lr 0.01 --sar-lambda 0.01 --alpha 0.7 --beta 0.3 --device cuda`. BatchNorm remains disabled. Momentum=0.9, weight_decay=0.0005. No `--layerwise-centering` flag is used.

As before, five rounds retain canonical prefixes and all 30 clients contribute to one shared model. R1 candidate labels are diagnostic only; R5 labels are applied after the fifth global aggregation. Each resulting cluster starts as an independent copy of the shared aggregate, with fresh post-aggregation OT caches for subsequent dispatch. Alpha history fusion remains 0.7. Drift monitoring is disabled during warm-up; zero triggers in this interval are not a detector precision result.

At R1/R5, the conv branch is the raw single-round update on conv1's common 8-channel prefix (224 weight+bias coordinates). The bias branch is the raw 10-class classifier bias update. Both subtract the actual dispatched model. Classifier weights are excluded; there is no transport or zero padding for these diagnostic embeddings.

All embedding means, RMS and energies use float64, without changing model/client training precision. Conv updates subtract the equal-client mean inside each rho group. The target RMS is sqrt(mean across all clients of their centered conv squared norm)). Positive-radius groups receive the common multiplicative factor RMS_all/RMS_group. Zero-radius groups, including singleton groups, stay zero with scale zero. Bias updates subtract the equal-client global mean. Concatenate the scaled conv and centered bias without individual or final unit normalization.

When all groups have positive RMS, the conv total squared residual norm is preserved and every group's RMS equals the target. If some groups are exactly zero, they cannot acquire a positive radius without inventing directions, so they stay zero; the total output energy is the original conv energy times the fraction of clients belonging to positive groups. Both cases are tested and logged.

These are actual optimizer updates, not isolated CE gradients: momentum, weight decay, SAR and prediction differences can affect them. Residual-energy dominance is measured, not assumed to prove causal signal relevance.

Diagnostic EMD is zero. Per-scenario total EMD is [0,0,0,0,120], all for the R5-to-R6 handoff. The 5-round local training/evaluation records are compared with Step 9; feature acceptance is assessed against the user-specified Step 8 reference (25/30, ARI=0.5386840202458424), not the regressed Step 9 figure.

Recompute from repository root using the adjacent audit and dependencies (NumPy, archived Steps 8/9 required):

```sh
python artifacts/day4/hotfix/step10/bias-rms-warmup/reproducibility/clusflot_bias_rms_warmup_audit.py
```

No 40-round run is included. Dataset labels/domain IDs are used only for retrospective evaluation. The label test uses 9,999 within-rho cluster-assignment permutations with seed 42 and add-one correction.
