"""Replay one unchanged Embedding-C round and retain its raw branch vectors.

This wrapper observes _warmup_embedding_panel without replacing its output.
It never reads labels or rotation-domain truth while training or clustering.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def input_digest(conv, head):
    digest = sha256()
    for part in (conv, head):
        digest.update(part.size.to_bytes(8, "little"))
        digest.update(part.tobytes(order="C"))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--capture-output", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, default=Path.cwd())
    capture_args, remaining = parser.parse_known_args()
    if capture_args.capture_output.suffix != ".npz":
        raise ValueError("Capture output must end in .npz")
    if capture_args.capture_output.exists() or capture_args.capture_output.with_suffix(".json").exists():
        raise FileExistsError("Refusing to overwrite an embedding capture")
    sys.path.insert(0, str(capture_args.runtime_root.resolve()))
    import numpy as np
    import torch
    import clusflot.core.server as server_module
    import run_cifar_bench as runner

    sys.argv = ["run_cifar_bench.py", *remaining]
    args = runner._args()
    if not (args.method == "clusflot" and args.scenario in ("feature-static", "label-static")
            and args.rounds == 1 and args.groupnorm and args.embedding_c
            and not args.embedding_classifier_only and not args.local_batchnorm
            and not getattr(args, "active_conv1_direction", False)):
        raise ValueError("Capture requires an unchanged one-round GroupNorm Embedding-C static run")
    expected_capture = args.output / args.scenario / args.method / f"seed-{args.seed}" / "embedding-r1.npz"
    if expected_capture.resolve() != capture_args.capture_output.resolve():
        raise ValueError("Capture path must be the run's seed directory / embedding-r1.npz")
    original = server_module._warmup_embedding_panel
    captured = []

    def observe(parts, rhos):
        conv, head = [torch.stack(layer).detach().cpu().to(torch.float64).contiguous().numpy().copy()
                      for layer in zip(*parts, strict=True)]
        returned = original(parts, rhos)
        captured.append((conv, head, np.asarray(rhos, dtype=np.float64), returned[1]))
        return returned

    server_module._warmup_embedding_panel = observe
    try:
        runner.main()
    finally:
        server_module._warmup_embedding_panel = original
    if len(captured) != 1:
        raise AssertionError(f"Expected exactly one observed panel, got {len(captured)}")
    conv, head, rates, statistics = captured[0]
    directory = expected_capture.parent
    config = json.loads((directory / "config.json").read_text())
    records = [json.loads(line) for line in (directory / "clients.jsonl").read_text().splitlines()]
    if len(records) != 1 or records[0]["round"] != 1:
        raise AssertionError("Capture must correspond to one completed round")
    ids = sorted(config["pruning_rates"], key=int)
    assert len(ids) == 30 and conv.shape == (30, 224) and head.shape == (30, 2570)
    assert all(rates[n] == config["pruning_rates"][i] for n, i in enumerate(ids))
    assert np.isfinite(conv).all() and np.isfinite(head).all()
    hashes = {i: input_digest(conv[n], head[n]) for n, i in enumerate(ids)}
    for n, i in enumerate(ids):
        diagnostic = records[0]["clients"][i]["embedding_diagnostic"]
        assert hashes[i] == diagnostic["input_sha256"] == statistics[n]["input_sha256"]
        assert diagnostic["embedding"] == "C" and diagnostic["applied"]
    np.savez_compressed(expected_capture, conv_raw=conv, head_raw=head, rhos=rates,
                        client_ids=np.asarray(ids, dtype=np.str_))
    metadata = {
        "round": 1, "scenario": args.scenario, "seed": args.seed, "captured_calls": 1,
        "capture_policy": "observe raw input; return the original panel and statistics unchanged",
        "capture_dtype": "float64", "conv_shape": list(conv.shape), "head_shape": list(head.shape),
        "client_order": ids, "input_sha256": hashes,
        "raw_l2": {i: statistics[n]["raw_l2"] for n, i in enumerate(ids)},
        "centered_l2": {i: statistics[n]["centered_l2"] for n, i in enumerate(ids)},
        "unit_l2": {i: statistics[n]["c_unit_l2"] for n, i in enumerate(ids)},
        "all_30_raw_hashes_match_clients_jsonl": True,
        "npz_sha256": sha256(expected_capture.read_bytes()).hexdigest(),
        "capture_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_uses_domain_or_label_truth_for_embedding": False,
    }
    expected_capture.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"CAPTURED {args.scenario} {metadata['npz_sha256']} 30x224+30x2570", flush=True)


if __name__ == "__main__":
    main()
