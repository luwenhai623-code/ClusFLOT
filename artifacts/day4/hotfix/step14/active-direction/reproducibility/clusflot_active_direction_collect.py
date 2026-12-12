"""Stream, checksum, and install Step14 R1 captures and active-direction drift logs."""

from base64 import b64decode, b64encode
import argparse
import binascii
import csv
from gzip import compress
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


TASK = "active-direction"
JOB = "clusflot-day4-diagnosis-" + TASK
WORK = Path("/private/tmp") / JOB
TARGET = Path("artifacts/day4/hotfix/step14/active-direction")
TRIALS = {
    "feature-r1": ("feature-static", "clusflot", 1),
    "label-r1": ("label-static", "clusflot", 1),
    "drift-clusflot": ("feature-drift", "clusflot", 40),
}
ARCHIVE_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
FILES = {"config.json", "rounds.csv", "clients.jsonl", "summary.json"}
CAPTURE_FILES = {"embedding-r1.npz", "embedding-r1.json"}
CHUNK_BYTES = 1024
COMMAND_LIMIT = 7600


def _destination(name: str) -> Path:
    scenario, method, _ = TRIALS[name]
    root = TARGET / "embedding" if name.endswith("-r1") else TARGET
    return root / scenario / method / "seed-42"


def _files(name: str) -> set[str]:
    return FILES | CAPTURE_FILES if name.endswith("-r1") else FILES


def _prefix(name: str, digest: str) -> str:
    return f"stream-{name}-{digest[:16]}-"


def _part(name: str, digest: str, offset: int) -> Path:
    return WORK / f"{_prefix(name, digest)}{offset}.bin"


def _validate_run(read, name: str) -> None:
    config = json.loads(read("config.json"))
    summary = json.loads(read("summary.json"))
    scenario, method, rounds = TRIALS[name]
    required = {
        "method": method, "scenario": scenario, "seed": 42, "protocol_seed": 42, "rounds": rounds,
        "drift_after": 20, "local_epochs": 3, "batch_size": 128, "optimizer": "sgd", "lr": 0.01, "device": "cuda",
        "architecture": "CIFAR10CNN+GroupNorm", "groupnorm": True, "archive_sha256": ARCHIVE_SHA256,
        "normalization": {
            "type": "GroupNorm", "num_groups": 1, "affine": False, "eps": 1e-5,
            "placement": "after_each_conv_before_relu",
        },
        "optimizer_options": {"momentum": 0.9, "weight_decay": 0.0005},
    }
    gpu = config.get("device_name")
    if (any(config.get(key) != value for key, value in required.items())
            or not isinstance(gpu, str) or not gpu.strip() or gpu.strip().lower() == "cpu"):
        raise ValueError(f"Unexpected common configuration or missing GPU model for {name}")
    if config.get("batchnorm_policy") or config.get("conv1_gradient_monitor"):
        raise ValueError(f"Unexpected local BatchNorm or gradient monitor for {name}")
    partition = config["partition"]
    assign = partition.get("assignment_sha256", "")
    if (not re.fullmatch(r"[a-f0-9]{64}", assign)
            or assign != config.get("manifest_sha256") or assign != config.get("split_sha256")
            or not re.fullmatch(r"[a-f0-9]{64}", config.get("initial_model_sha256", ""))):
        raise ValueError(f"Invalid protocol or initial-model digest for {name}")
    if scenario == "label-static" and partition.get("beta") != 0.3:
        raise ValueError(f"Unexpected label partition for {name}")
    settings = config["method_settings"]
    if method == "clusflot":
        embedding_settings = {
            "alpha": 0.7, "sar_lambda": 0.01, "embedding_c": True, "warmup_rounds": 1,
            "warmup_embedding": "round1_embedding_c",
            "warmup_embedding_definition": "unit_rho_centered_conv_plus_unit_global_centered_full_ot_classifier",
            "warmup_head_projection": "sparse_ot_same_plan_upload_minus_dispatch",
            "warmup_head_reference": "shared_model_before_round_aggregation",
            "warmup_embedding_dtype": "float64", "warmup_diagnostic_rounds": [1],
            "warmup_diagnostic_ot": "reuse_round_one_aggregation_alignment",
            "warmup_cluster_initialization": "per_cluster_sparse_ota",
            "warmup_initialization": "prefix_slice", "warmup_linkage": "ward",
        }
        if settings.get("embedding_classifier_only"):
            raise ValueError(f"Unexpected classifier-only mode for {name}")
        if (any(settings.get(key) != value for key, value in embedding_settings.items())
                or any(settings.get(flag) for flag in ("embedding_panel", "width_centering",
                                                       "layerwise_centering", "bias_rms_embedding"))):
            raise ValueError(f"Unexpected ClusFLOT embedding settings for {name}")
        if name == "drift-clusflot":
            active_settings = {
                "active_conv1_direction": True, "anchor_projection_layers": 3,
                "direction_layers": ["features.0", "features.9", "classifier"],
                "direction_layer_weighting": "equal_mean_cosine",
                "direction_coordinates": "candidate_cache_selected_output_input_kernel_and_bias",
                "direction_unobserved_coordinates": "excluded_from_update_and_reference_norms",
                "direction_update": "same_cache_sparse_upload_minus_dispatch",
                "direction_reference": "candidate_cluster_minus_initial_model_on_same_selected_coordinates",
                "direction_zero_vector_cosine": 0.0,
            }
            if any(settings.get(key) != value for key, value in active_settings.items()):
                raise ValueError("Missing or inconsistent active-coordinate direction configuration")
        elif settings.get("active_conv1_direction"):
            raise ValueError("R1 observer runs must use unchanged Step13 direction settings")
    elif settings != {"rolling_stride": 0, "aggregation": "sample_weighted_available_positions"}:
        raise ValueError(f"Unexpected HeteroFL settings for {name}")

    expected_rounds = list(range(1, rounds + 1))
    round_rows = list(csv.DictReader(StringIO(read("rounds.csv").decode("utf-8-sig"))))
    client_rows = [json.loads(line) for line in read("clients.jsonl").splitlines()]
    if ([int(row["round"]) for row in round_rows] != expected_rounds
            or [row["round"] for row in client_rows] != expected_rounds
            or summary.get("rounds_completed") != rounds
            or any(len(row["clients"]) != 30 for row in client_rows)):
        raise ValueError(f"Incomplete {rounds}-round run for {name}")
    solves = [int(row["emd_solves"]) for row in round_rows]
    if (method == "clusflot" and solves[0] != 120) or (method == "heterofl" and any(solves)):
        raise ValueError(f"Unexpected EMD counts for {name}")
    if summary.get("total_emd_solves") != sum(solves):
        raise ValueError(f"EMD totals disagree for {name}")
    initial_offsets = config["initial_label_offsets"]
    post_offsets = config["post_shift_label_offsets"]
    shifted = {str(client) for client in config["shifted_subjects"]}
    if scenario == "feature-drift":
        if (shifted != {"2", "7", "9", "11", "18", "22", "27", "28", "29"}
                or any(post_offsets[client] != ((offset + 1) % 3 if client in shifted else offset)
                       for client, offset in initial_offsets.items())):
            raise ValueError(f"Unexpected feature drift assignment for {name}")
    for row in client_rows:
        expected_diagnostic = method == "clusflot" and row["round"] == 1
        for client_id, client in row["clients"].items():
            expected_shift = scenario == "feature-drift" and row["round"] > 20 and client_id in shifted
            offsets = post_offsets if scenario == "feature-drift" and row["round"] > 20 else initial_offsets
            if client.get("shifted") is not expected_shift or client.get("label_offset") != offsets[client_id]:
                raise ValueError(f"Unexpected feature drift phase for {name}, round {row['round']}")
            diag = client.get("embedding_diagnostic")
            if expected_diagnostic:
                if (not diag or diag.get("applied") is not True or diag.get("embedding") != "C"
                        or diag.get("cluster") != client.get("cluster")
                        or diag.get("conv_prefix_width") != 8 or diag.get("head_reference_width") != 256
                        or diag.get("vector_dimensions") != {"A": 2570, "B": 224, "C": 2794}
                        or not re.fullmatch(r"[a-f0-9]{64}", diag.get("input_sha256", ""))):
                    raise ValueError(f"Unexpected R1 embedding diagnostic for {name}")
            elif diag is not None:
                raise ValueError(f"Unexpected embedding diagnostic outside ClusFLOT R1 for {name}")
    if name.endswith("-r1"):
        capture = json.loads(read("embedding-r1.json"))
        raw = read("embedding-r1.npz")
        if capture.get("npz_sha256") != sha256(raw).hexdigest():
            raise ValueError(f"Embedding capture archive checksum mismatch for {name}")
        auxiliary = json.loads((WORK / "auxiliary.sha256.json").read_text())
        people = client_rows[0]["clients"]
        expected_capture = {
            "round": 1, "scenario": scenario, "seed": 42, "captured_calls": 1,
            "capture_dtype": "float64", "conv_shape": [30, 224], "head_shape": [30, 2570],
            "all_30_raw_hashes_match_clients_jsonl": True,
            "training_uses_domain_or_label_truth_for_embedding": False,
            "capture_script_sha256": auxiliary["clusflot_embedding_weight_capture.py"],
            "input_sha256": {i: p["embedding_diagnostic"]["input_sha256"] for i, p in people.items()},
        }
        if any(capture.get(key) != value for key, value in expected_capture.items()):
            raise ValueError(f"Unexpected raw embedding capture provenance for {name}")


def _result_archive(name: str, digest: str) -> Path:
    return WORK / f"result-{name}-{digest}.zip"


def _verify_installed(name: str, digest: str) -> None:
    cell = _destination(name)
    files = _files(name)
    if {path.name for path in cell.iterdir()} != files:
        raise ValueError(f"Existing destination is incomplete: {cell}")
    raw = _result_archive(name, digest).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Saved result archive checksum mismatch for {name}")
    with ZipFile(BytesIO(raw)) as archive:
        if len(archive.namelist()) != len(files) or set(archive.namelist()) != files:
            raise ValueError(f"Unexpected saved archive entries for {name}")
        if any((cell / member).read_bytes() != archive.read(member) for member in files):
            raise ValueError(f"Installed files no longer match the verified result archive for {name}")
    _validate_run(lambda member: (cell / member).read_bytes(), name)

def _install(name: str, digest: str, length: int) -> None:
    if length < 1:
        raise ValueError(f"Invalid archive length for {name}: {length}")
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
        files = _files(name)
        if len(names) != len(files) or set(names) != files:
            raise ValueError(f"Unexpected archive entries for {name}: {names}")
        _validate_run(archive.read, name)
        stage = Path(temp) / "seed-42"
        stage.mkdir()
        for member in names:
            (stage / member).write_bytes(archive.read(member))
        saved_archive = _result_archive(name, digest)
        saved_stage = saved_archive.with_suffix(".part")
        saved_stage.write_bytes(raw)
        saved_stage.replace(saved_archive)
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
        entries.append(f"@{{Name='{name}'; Digest='{digest}'; Skip=@({skip})}}")
    ps = f"""
$ErrorActionPreference='Stop'
Set-Location (Join-Path $env:USERPROFILE '{JOB}')
foreach ($task in @({','.join(entries)})) {{
    $name=$task.Name
    $archive=Join-Path (Get-Location).Path "$name.zip"
    if ((Get-FileHash -Algorithm SHA256 $archive).Hash.ToLower() -ne $task.Digest) {{ throw "Result archive checksum mismatch: $name" }}
    $bytes=[IO.File]::ReadAllBytes($archive)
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
    compressed = b64encode(compress(ps.encode("utf-8"), mtime=0)).decode("ascii")
    bootstrap = (
        f"$m=[IO.MemoryStream]::new([Convert]::FromBase64String('{compressed}')); "
        "$z=[IO.Compression.GzipStream]::new($m,[IO.Compression.CompressionMode]::Decompress); "
        "& ([ScriptBlock]::Create([IO.StreamReader]::new($z).ReadToEnd()))"
    )
    command = '"' + bootstrap + '"'
    if len(command) > COMMAND_LIMIT:
        raise ValueError("Windows resume command too long; collect one cell at a time with --trial")
    return ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=17",
            "-o", "ServerAliveInterval=8", "-o", "ServerAliveCountMax=3",
            *options, "clusflot-gpu", "powershell", "-NoProfile", "-NonInteractive", "-Command", command]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", choices=tuple(TRIALS), action="append",
                        help="Collect only the named completed cell. May be repeated.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--completed-only", dest="require_all", action="store_false",
                           help="Collect only cells with DONE markers (default).")
    selection.add_argument("--require-all", action="store_true",
                           help="Require all three DONE markers before making any request.")
    parser.set_defaults(require_all=False)
    args = parser.parse_args()
    log = (WORK / "progress.log").read_text(encoding="utf-8", errors="replace")
    choices = "|".join(re.escape(name) for name in TRIALS)
    done_markers = re.findall(rf"^DONE {TASK} ({choices}) ([a-f0-9]{{64}})$", log, re.M)
    start_markers = re.findall(rf"^START {TASK} ({choices}) ([a-f0-9]{{64}})$", log, re.M)
    requested = tuple(dict.fromkeys(args.trial or TRIALS))
    all_done = dict(done_markers)
    expected = {name: all_done[name] for name in requested if name in all_done}
    if args.require_all and set(all_done) != set(TRIALS):
        raise RuntimeError("Some cells have not emitted DONE markers")
    not_ready = [name for name in requested if name not in expected]
    if not_ready:
        print(f"Pending DONE markers: {', '.join(not_ready)}", flush=True)
    if not expected:
        return
    local_source = (WORK / "source.sha256").read_text().strip()
    if sha256((WORK / "source.zip").read_bytes()).hexdigest() != local_source:
        raise RuntimeError("The local runtime ZIP does not match its recorded SHA-256")
    for name, digest in expected.items():
        if ({value for marker, value in start_markers if marker == name} != {local_source}
                or {value for marker, value in done_markers if marker == name} != {digest}):
            raise RuntimeError(f"Inconsistent START or DONE digests for {name}")
    for name in expected:
        cell = _destination(name)
        if cell.exists():
            _verify_installed(name, expected[name])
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
