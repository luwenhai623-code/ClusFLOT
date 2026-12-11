# Day 4 final CIFAR reproducibility

The source archive contains the exact 17 Step 15 runtime files, unchanged, verified against [source commit](https://github.com/luwenhai623-code/ClusFLOT/commit/2f074a459ca9c0aefef98ecb2c4a316d5428a188). The public result commit can be later because measurements do not exist before execution.

`protocol.json` contains all 10 invocations. Each feature-pair invocation shares only R1–20 and independently completes the static and drift branches. There are 15 logical 40-round results (600 logged rounds), but 500 physical training rounds. Per-scenario statistics include their common prefix; physical totals must deduplicate it. The CPU protocol test compares five methods' paired runs with independent branches, client logs, final model hashes and EMD counts.

`source.zip`, `source.sha256`, `source-manifest.json`, `commit-verification.json` bind the source bytes. `run.log` contains actual START/DONE events. `collected/*.json` binds every verified result ZIP, raw file and command to the source commit. Test snapshots and logs reproduce validation on a clean extraction.

## Portable rerun

Extract `source.zip` to a fresh directory, provide the official CIFAR-10 Python archive, and invoke `run-command.ps1` from that directory. CUDA PyTorch supporting BF16 is required. The script refuses an existing output directory. All five methods use the same GroupNorm backbone, split/rho assignment, SGD options and total local epoch budget. MSCFL allocates 1 epoch to full-model pretraining and 2 to the pruned model; its Pre accuracy is measured with the full model. SubFLOT retains alpha=0.5 and complete OTP/OTA each round; ClusFLOT uses alpha=0.7, Sparse OTA, Embedding C and cluster-mean directions. FLOPs count Conv/Linear operations only.

## Worker recovery

The archived launch/worker/watch/collector scripts document this execution. On this Windows SSH host, Start-Process can be terminated when its bootstrap connection exits; when present, `bootstrap-fallback.json` records the Win32_Process.Create fallback that started the identical worker independently. This changes process launch only, not source, arguments, data or measurements. The worker holds a Windows OS lock, atomically claims each cell, stores child PID and creation time, and hashes every runtime file before training. A disconnected SSH watcher can reattach from its byte offset without restarting training. A restarted supervisor attaches to the existing child or validates its complete outputs. It never automatically retrains a claimed incomplete cell. Do not delete claim or failure files; inspect preserved logs if a cell fails.

The collector can receive a completed worker cell while later cells train. It streams resumable checksummed blocks, validates all raw configurations and 40 rounds, then atomically installs each scenario. It rejects conflicting existing content. `execution.json` describes shared-prefix accounting and observed process wall time; a recovered supervisor omits elapsed time it cannot measure reliably.
