"""Stream, checksum, and install the two GroupNorm health validation ZIPs into the working repository."""

from base64 import b64decode, b64encode
import binascii
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


TASK = "groupnorm-health"
JOB = "clusflot-day4-diagnosis-" + TASK
WORK = Path("/private/tmp") / JOB
TARGET = Path("artifacts/day4/hotfix/step11/groupnorm-health")
TRIALS = {
    "feature-static": ("feature-static", "clusflot", 5),
    "label-static": ("label-static", "clusflot", 5),
}
FILES = {"config.json", "rounds.csv", "clients.jsonl", "summary.json"}
CHUNK_BYTES = 1024


def _destination(name: str) -> Path:
    scenario, method, _ = TRIALS[name]
    return TARGET / scenario / method / "seed-42"


def _prefix(name: str, digest: str) -> str:
    return f"stream-{name}-{digest[:16]}-"


def _part(name: str, digest: str, offset: int) -> Path:
    return WORK / f"{_prefix(name, digest)}{offset}.bin"


def _validate_run(read, name: str) -> None:
    config = json.loads(read("config.json"))
    summary = json.loads(read("summary.json"))
    scenario, method, rounds = TRIALS[name]
    required = {
        "method": method, "scenario": scenario, "seed": 42, "rounds": rounds,
        "local_epochs": 3, "batch_size": 128, "optimizer": "sgd", "lr": 0.01, "device": "cuda",
        "architecture": "CIFAR10CNN+GroupNorm", "groupnorm": True,
        "normalization": {
            "type": "GroupNorm", "num_groups": 1, "affine": False, "eps": 1e-5,
            "placement": "after_each_conv_before_relu",
        },
        "conv1_gradient_monitor": {
            "prefix_channels": 8, "parameters": "first_conv_prefix_weight_and_bias",
            "scope": "loss_gradient_before_optimizer_step", "step_averaging": "equal_optimizer_steps",
            "first_step_ce_equivalent": True,
        },
    }
    if any(config.get(key) != value for key, value in required.items()) or config.get("batchnorm_policy"):
        raise ValueError(f"Unexpected experiment configuration for {name}")
    settings = config["method_settings"]
    if settings.get("alpha") != 0.7 or settings.get("sar_lambda") != 0.01:
        raise ValueError(f"Unexpected alpha or SAR for {name}")
    warmup_settings = {
        "warmup_rounds": 5,
        "width_centering": True,
        "warmup_initialization": "fixed_prefix_each_warmup_round_with_history_fusion",
        "warmup_aggregation": "all_clients_sample_weighted_available_prefix_coordinates",
        "warmup_cluster_initialization": "clone_final_shared_aggregate",
        "warmup_diagnostic_rounds": [1, 5],
        "warmup_drift_monitoring": "disabled_history_cleared_at_split",
        "embedding_panel": True,
        "layerwise_centering": False,
        "bias_rms_embedding": False,
        "warmup_embedding": "same_snapshot_ABC_panel",
        "warmup_applied_panel": "C",
        "warmup_panel_definitions": {
            "A": "raw_full_ot_classifier_update",
            "B": "raw_conv_prefix_centered_within_rho",
            "C": "unit_rho_centered_conv_plus_unit_global_centered_full_ot_classifier",
        },
        "warmup_head_projection": "sparse_ot_same_plan_upload_minus_dispatch",
        "warmup_head_reference": "shared_model_before_round_aggregation",
        "warmup_singleton_centering": "zero_conv_residual",
        "warmup_embedding_dtype": "float64",
        "warmup_diagnostic_ot": "fresh_per_client_once_shared_by_three_panels",
    }
    if any(settings.get(key) != value for key, value in warmup_settings.items()):
        raise ValueError(f"Unexpected centered warm-up configuration for {name}")
    if config.get("optimizer_options") != {"momentum": 0.9, "weight_decay": 0.0005}:
        raise ValueError(f"Unexpected SGD momentum or weight decay for {name}")
    expected_rounds = list(range(1, rounds + 1))
    round_rows = list(csv.DictReader(StringIO(read("rounds.csv").decode("utf-8-sig"))))
    client_rows = [json.loads(line) for line in read("clients.jsonl").splitlines()]
    if ([int(row["round"]) for row in round_rows] != expected_rounds
            or [row["round"] for row in client_rows] != expected_rounds
            or summary.get("rounds_completed") != rounds):
        raise ValueError(f"Incomplete run for {name}")
    if [row["strategy"] for row in round_rows] != ["shared_prefix_warmup"] * 4 + ["warmup_split"]:
        raise ValueError(f"Unexpected shared and split phases for {name}")
    if [int(row["emd_solves"]) for row in round_rows] != [120, 0, 0, 0, 240]:
        raise ValueError(f"Unexpected per-round EMD counts for {name}")
    for row in client_rows:
        round_id = row["round"]
        if len(row["clients"]) != 30:
            raise ValueError(f"Unexpected client count in {name} at round {round_id}")
        for client in row["clients"].values():
            train = client["training"]
            grad = train["conv1_gradients"]
            if (grad.get("parameter_elements") != 224 or grad.get("prefix_channels") != 8
                    or grad.get("steps") != train["steps"] or grad.get("steps", 0) < 1
                    or grad.get("scope") != "loss_gradient_before_optimizer_step"
                    or grad.get("first_step_ce_equivalent") is not True
                    or any(not math.isfinite(grad[key]) or grad[key] < 0
                           for key in ("first_step_l2", "mean_step_l2", "rms_step_l2"))):
                raise ValueError(f"Unexpected GroupNorm gradient log at round {round_id} for {name}")
            if (client.get("warmup_diagnostic_emd_solves") != (4 if round_id in (1, 5) else 0)
                    or client.get("warmup_transition_emd_solves") != (4 if round_id == 5 else 0)):
                raise ValueError(f"Unexpected per-client EMD counts at round {round_id} for {name}")
            diag = client.get("warmup_diagnostic")
            if round_id in (1, 5):
                if (not diag or diag.get("applied") is not (round_id == 5)
                        or diag.get("applied_panel") != ("C" if round_id == 5 else None)
                        or diag.get("conv_prefix_width") != 8 or diag.get("head_reference_width") != 256
                        or diag.get("vector_dimensions") != {"A": 2570, "B": 224, "C": 2794}
                        or set(diag.get("panel_clusters", {})) != {"A", "B", "C"}
                        or diag.get("cluster") != diag["panel_clusters"]["C"]
                        or (round_id == 5 and client["cluster"] != diag["cluster"])
                        or not re.fullmatch(r"[a-f0-9]{64}", diag.get("input_sha256", ""))):
                    raise ValueError(f"Unexpected panel diagnostic at round {round_id} for {name}")
            elif diag is not None:
                raise ValueError(f"Unexpected diagnostic at round {round_id} for {name}")


def _install(name: str, digest: str, length: int) -> None:
    parts = [_part(name, digest, offset) for offset in range(0, length, CHUNK_BYTES)]
    if any(not path.exists() for path in parts):
        print(f"Stream ended with missing blocks for {name}, retrying", flush=True)
        return
    raw = b"".join(path.read_bytes() for path in parts)
    if len(raw) != length or sha256(raw).hexdigest() != digest:
        for path in parts:
            path.unlink()
        print(f"SHA-256 mismatch for {name}, restarting its stream", flush=True)
        return
    cell = _destination(name)
    cell.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cell.parent) as temp, ZipFile(BytesIO(raw)) as archive:
        names = archive.namelist()
        if len(names) != len(FILES) or set(names) != FILES:
            raise ValueError(f"Unexpected archive entries for {name}: {names}")
        _validate_run(archive.read, name)
        stage = Path(temp) / "seed-42"
        stage.mkdir()
        for member in names:
            (stage / member).write_bytes(archive.read(member))
        stage.rename(cell)
    print(f"Collected and verified {name} ({length} bytes, SHA-256 {digest})", flush=True)


def _stream_command(pending: dict[str, str], attempt: int) -> list[str]:
    entries = []
    for name, digest in pending.items():
        prefix = _prefix(name, digest)
        offsets = []
        for part in WORK.glob(f"{prefix}*.bin"):
            offset = part.stem.removeprefix(prefix)
            if offset.isdigit() and part.stat().st_size == CHUNK_BYTES and int(offset) % CHUNK_BYTES == 0:
                offsets.append(int(offset))
        skip = ",".join(str(offset) for offset in sorted(offsets))
        entries.append(f"@{{Name='{name}'; Skip=@({skip})}}")
    ps = f"""
$ErrorActionPreference='Stop'
Set-Location (Join-Path $env:USERPROFILE '{JOB}')
foreach ($task in @({','.join(entries)})) {{
    $name=$task.Name
    $bytes=[IO.File]::ReadAllBytes((Join-Path (Get-Location).Path "$name.zip"))
    for ($i=0; $i -lt $bytes.Length; $i+={CHUNK_BYTES}) {{
        if ($task.Skip -contains $i) {{ continue }}
        $part=[Convert]::ToBase64String($bytes,$i,[Math]::Min({CHUNK_BYTES},$bytes.Length-$i))
        [Console]::Out.WriteLine("$name $i $part")
        [Console]::Out.Flush()
        Start-Sleep -Milliseconds 100
    }}
    [Console]::Out.WriteLine("END $name $($bytes.Length)")
    [Console]::Out.Flush()
}}
"""
    options = [] if attempt % 2 else ["-o", "ProxyCommand=none"]
    encoded = b64encode(ps.encode("utf-16le")).decode("ascii")
    return ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=17",
            "-o", "ServerAliveInterval=8", "-o", "ServerAliveCountMax=3",
            *options, "clusflot-gpu", "powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]


def main() -> None:
    log = (WORK / "progress.log").read_text()
    markers = re.findall(rf"^DONE {TASK} (feature-static|label-static) ([a-f0-9]{{64}})$", log, re.M)
    expected = dict(markers)
    if set(expected) != set(TRIALS):
        raise RuntimeError("Both trials must emit DONE markers before collection")
    for name in expected:
        cell = _destination(name)
        if cell.exists():
            if {path.name for path in cell.iterdir()} != FILES:
                raise ValueError(f"Existing destination is incomplete: {cell}")
            _validate_run(lambda member: (cell / member).read_bytes(), name)
    for attempt in range(1, 9):
        pending = {name: digest for name, digest in expected.items() if not _destination(name).is_dir()}
        if not pending:
            break
        print(f"Opening continuous log stream, attempt {attempt}", flush=True)
        with subprocess.Popen(_stream_command(pending, attempt), stdout=subprocess.PIPE) as process:
            for line in process.stdout:
                words = line.split()
                if len(words) != 3:
                    continue
                name_bytes, offset_bytes, data = words
                if name_bytes == b"END" and offset_bytes.decode("ascii", errors="replace") in pending and data.isdigit():
                    name = offset_bytes.decode("ascii")
                    _install(name, pending[name], int(data))
                    continue
                name = name_bytes.decode("ascii", errors="replace")
                if name not in pending or not offset_bytes.isdigit():
                    continue
                offset = int(offset_bytes)
                try:
                    block = b64decode(data, validate=True)
                except binascii.Error:
                    continue
                if offset % CHUNK_BYTES or not 0 < len(block) <= CHUNK_BYTES:
                    raise ValueError(f"Unexpected block offset/size for {name}: {offset}/{len(block)}")
                final = _part(name, pending[name], offset)
                stage = final.with_suffix(".part")
                stage.write_bytes(block)
                stage.replace(final)
            process.wait()
    missing = [name for name in expected if not _destination(name).is_dir()]
    if missing:
        raise RuntimeError(f"Failed to collect: {', '.join(missing)}")


if __name__ == "__main__":
    main()
