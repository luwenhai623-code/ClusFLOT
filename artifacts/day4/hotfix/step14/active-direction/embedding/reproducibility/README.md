# R1 branch-weight diagnosis

Previous Step11–13 logs retained norms, hashes and assignments, but no recoverable raw vectors or checkpoints. This diagnosis therefore replays **one unchanged round per static scenario**, captures the original Embedding-C inputs, and evaluates all three declared weights offline on those identical inputs. It does not run a new long training job or apply a selected weight to Step14's drift trial.

`clusflot_embedding_weight_capture.py` wraps the production runner without changing its embedding outputs. Invoke it using the normal Step13 GroupNorm + Embedding-C arguments and `--rounds 1`, with:

```text
--capture-output <output>/<scenario>/clusflot/seed-42/embedding-r1.npz
```

The wrapper can take `--runtime-root` if it is stored outside the runtime source directory. Do not enable `--active-conv1-direction` for these replays. All other optimizer, data, pruning, alpha and SAR settings are held at Step13 values. The resulting cell contains the four standard logs plus `embedding-r1.npz` and `embedding-r1.json`.

The NPZ stores only raw float64 conv-prefix updates, raw float64 full aligned classifier updates, pruning rates and client IDs. Client order is numerical; the random insertion order of the pruning-rate configuration dictionary is not used. Every captured client hash is checked against the original production diagnostic before a capture is accepted.

Run the standalone audit from the repository root:

```sh
.venv-day1/bin/python artifacts/day4/hotfix/step14/active-direction/embedding/reproducibility/clusflot_embedding_weight_audit.py
```

The audit checks exact Step12 R1 client records, non-timing round fields, input hashes, baseline cluster assignments, and reference label p. It then tests **squared-distance weights** `(0.5,0.5)`, `(0.35,0.65)`, `(0.4,0.6)` using `[sqrt(w_conv)*unit_conv, sqrt(w_head)*unit_head]`. The baseline differs from unweighted C only by one global positive scalar, preserving Ward clustering. Multiplying directly by `(0.35,0.65)` would instead square those coefficients in the distance and is not the same definition.

Raw input hashes are exact. Norm diagnostics are compared with `rtol=1e-12, atol=1e-15` to accommodate CPU reduction rounding across worker and audit platforms. All features come solely from client updates. Rotation and label truth are used only for post-hoc scoring. Label association uses the same 9,999 within-rho permutations and seed 42 as Step12. These are exploratory clustering diagnostics, not accuracy significance tests.
