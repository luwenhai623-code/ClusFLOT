"""Prepare or run the two R1 embedding captures and one 40-round active-direction trial on the existing Windows worker."""

from base64 import b64encode
from gzip import compress
from difflib import SequenceMatcher
from hashlib import file_digest, sha256
import argparse
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from zlib import compress as deflate


TASK = "active-direction"
JOB = "clusflot-day4-diagnosis-" + TASK
WORK = Path("/private/tmp") / JOB
BASE = "clusflot-day4-diagnosis-groupnorm-drift-head"
PATCHER_HOME = "clusflot-day4-diagnosis-label-no-bn-alpha07"
EXPECTED_CHANGES = {"clusflot/core/server.py", "clusflot/core/ot_align.py", "run_cifar_bench.py", "run_har_bench.py"}
COMMAND_LIMIT = 7600
STAGED_PART_SIZE = 2300
ARCHIVE_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
CAPTURE_NAME = "clusflot_embedding_weight_capture.py"


def _prepare_overlay() -> None:
    root = Path.cwd()
    base = WORK.parent / BASE
    previous_hash = (base / "source.sha256").read_text().split()[0].lower()
    with (base / "source.zip").open("rb") as archive:
        if file_digest(archive, "sha256").hexdigest() != previous_hash:
            raise ValueError("Step13 baseline source archive SHA-256 mismatch")
    before_hash, after_hash = sha256(), sha256()
    changes, modified = {}, {}
    with ZipFile(base / "source.zip") as archive:
        files = archive.namelist()
        if len(files) != len(set(files)) or len(files) != 17:
            raise ValueError("Expected exactly 17 unique baseline runtime files")
        for name in files:
            old = archive.read(name)
            new = (root / name).read_bytes()
            modified[name] = new
            prefix = name.encode("utf-8") + b"\0"
            before_hash.update(prefix + sha256(old).digest())
            after_hash.update(prefix + sha256(new).digest())
            if old == new:
                continue
            before = old.decode("utf-8").splitlines(keepends=True)
            after = new.decode("utf-8").splitlines(keepends=True)
            changes[name] = [
                [left, right, after[first:last]]
                for tag, left, right, first, last in SequenceMatcher(a=before, b=after, autojunk=False).get_opcodes()
                if tag != "equal"
            ]
    actual = set(changes)
    if actual != EXPECTED_CHANGES:
        raise ValueError(f"Expected {sorted(EXPECTED_CHANGES)}, found {sorted(actual)}")
    print(f"Verified source overlay: {', '.join(sorted(actual))}", flush=True)
    WORK.mkdir(exist_ok=True)
    with ZipFile(WORK / "source.zip", "w", ZIP_DEFLATED) as archive:
        for name, data in modified.items():
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, data)
    with (WORK / "source.zip").open("rb") as archive:
        digest = file_digest(archive, "sha256").hexdigest()
    (WORK / "source.sha256").write_text(digest + "\n")
    delta = {"files": files, "before": before_hash.hexdigest(), "after": after_hash.hexdigest(), "changes": changes}
    (WORK / "changes.json").write_text(json.dumps(delta, indent=2) + "\n")


def _encode_command(script: str) -> str:
    compressed = b64encode(compress(script.encode("utf-8"), mtime=0)).decode("ascii")
    ps = (
        f"$m=[IO.MemoryStream]::new([Convert]::FromBase64String('{compressed}')); "
        "$z=[IO.Compression.GzipStream]::new($m,[IO.Compression.CompressionMode]::Decompress); "
        "& ([ScriptBlock]::Create([IO.StreamReader]::new($z).ReadToEnd()))"
    )
    return '"' + ps + '"'


def _ssh_command(command: str, attempt: int) -> list[str]:
    options = [] if attempt % 2 else ["-o", "ProxyCommand=none"]
    return ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=4",
            *options, "clusflot-gpu", "powershell", "-NoProfile", "-NonInteractive", "-Command", command]


def _stage_payload(parts: tuple[tuple[str, str], ...]) -> None:
    for name, part in parts:
        part_digest = sha256(part.encode("ascii")).hexdigest()
        script = f"""
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$work=Join-Path $env:USERPROFILE '{JOB}'
New-Item -ItemType Directory -Path $work -Force | Out-Null
if ((Test-Path (Join-Path $work 'training.started')) -or (Test-Path (Join-Path $work 'results'))) {{ throw 'Run already started' }}
$part=Join-Path $work '{name}'
if ((-not (Test-Path $part)) -or ((Get-FileHash -Algorithm SHA256 $part).Hash -ne '{part_digest}')) {{
    [IO.File]::WriteAllText($part,'{part}')
}}
if ((Get-FileHash -Algorithm SHA256 $part).Hash -ne '{part_digest}') {{ throw 'Overlay chunk checksum mismatch' }}
Write-Output 'VERIFIED {part_digest}'
"""
        command = _encode_command(script)
        if len(command) > COMMAND_LIMIT:
            raise ValueError(f"Windows staging command too long: {len(command)}")
        for attempt in range(1, 9):
            try:
                run = subprocess.run(_ssh_command(command, attempt), capture_output=True, timeout=42)
            except subprocess.TimeoutExpired:
                print(f"Timed out transferring {name}, attempt {attempt}", flush=True)
                continue
            if run.returncode == 0 and f"VERIFIED {part_digest}".encode() in run.stdout.splitlines():
                print(f"Verified {name}", flush=True)
                break
            if b"Run already started" in run.stderr or b"Run already started" in run.stdout:
                raise RuntimeError("The remote job already started")
            print(f"Retrying {name} after exit {run.returncode}, attempt {attempt}", flush=True)
        else:
            raise RuntimeError(f"Could not confirm overlay file {name}")


def _build_command() -> tuple[str, tuple[tuple[str, str], ...]]:
    digest = (WORK / "source.sha256").read_text().split()[0].lower()
    with (WORK / "source.zip").open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError("Active-direction source archive SHA-256 mismatch")
    data = json.loads((WORK / "changes.json").read_text())
    payload = b64encode(deflate(json.dumps(data, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    payload_digest = sha256(payload.encode("ascii")).hexdigest()
    capture_bytes = (WORK.parent / CAPTURE_NAME).read_bytes()
    compile(capture_bytes, CAPTURE_NAME, "exec")
    capture_digest = sha256(capture_bytes).hexdigest()
    capture_payload = b64encode(compress(capture_bytes, mtime=0)).decode("ascii")
    (WORK / CAPTURE_NAME).write_bytes(capture_bytes)
    (WORK / "auxiliary.sha256.json").write_text(json.dumps({CAPTURE_NAME: capture_digest}, indent=2) + "\n")
    full = f"""
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$work=Join-Path $env:USERPROFILE '{JOB}'
$base=Join-Path $env:USERPROFILE '{BASE}'
$patcher=Join-Path $env:USERPROFILE '{PATCHER_HOME}/patch.py'
$archive=Join-Path $env:USERPROFILE 'clusflot-day4-cifar-gpu.k91sEj-data.tar.gz'
$python=Join-Path $env:USERPROFILE 'ClusFLOT-Day1/.venv-gpu/Scripts/python.exe'
New-Item -ItemType Directory -Path $work -Force | Out-Null
Set-Location $work
if ((Test-Path 'training.started') -or (Test-Path 'results')) {{ throw 'Run already started. Inspect the existing output.' }}
if ((Get-FileHash -Algorithm SHA256 $archive).Hash -ne '{ARCHIVE_SHA256}') {{ throw 'CIFAR archive digest mismatch' }}
$payload=Join-Path $work 'payload.txt'
OVERLAY_SETUP
if ((Get-FileHash -Algorithm SHA256 $payload).Hash -ne '{payload_digest}') {{ throw 'Combined overlay checksum mismatch' }}
& $python $patcher $base $work $payload
if ($LASTEXITCODE -ne 0) {{ throw 'Applying the source overlay failed' }}
CAPTURE_SETUP
if ((Get-FileHash -Algorithm SHA256 (Join-Path $work '{CAPTURE_NAME}')).Hash -ne '{capture_digest}') {{ throw 'Embedding capture script checksum mismatch' }}
Write-Output 'VERIFIED capture {capture_digest}'
[IO.File]::Open((Join-Path $work 'training.started'),[IO.FileMode]::CreateNew,[IO.FileAccess]::Write).Dispose()
foreach ($trial in @(
    @{{Name='feature-r1'; Scenario='feature-static'; Rounds=1; Capture=$true}},
    @{{Name='label-r1'; Scenario='label-static'; Rounds=1; Capture=$true}},
    @{{Name='drift-clusflot'; Scenario='feature-drift'; Rounds=40; Capture=$false}}
)) {{
    $name=$trial.Name
    $scenario=$trial.Scenario
    $extra=@('--embedding-c','--alpha','0.7','--sar-lambda','0.01')
    if ($name -eq 'drift-clusflot') {{ $extra+=@('--active-conv1-direction','--drift-after','20') }}
    $r="results/$scenario/clusflot/seed-42"
    Write-Output "START {TASK} $name {digest}"
    $common=@('--scenario',$scenario,'--beta','0.3','--method','clusflot','--device','cuda','--seed','42','--rounds',"$($trial.Rounds)",'--groupnorm','--local-epochs','3','--batch-size','128','--optimizer','sgd','--lr','0.01','--archive',$archive,'--output','results')
    if ($trial.Capture) {{
        & $python -u {CAPTURE_NAME} --capture-output "$r/embedding-r1.npz" @common @extra
    }} else {{
        & $python -u run_cifar_bench.py @common @extra
    }}
    if ($LASTEXITCODE -ne 0) {{ throw "Failed cell $name" }}
    $files=@("$r/config.json","$r/rounds.csv","$r/summary.json","$r/clients.jsonl")
    if ($trial.Capture) {{ $files+=@("$r/embedding-r1.npz","$r/embedding-r1.json") }}
    Compress-Archive -LiteralPath $files -DestinationPath "$name.zip"
    $resultDigest=(Get-FileHash -Algorithm SHA256 "$name.zip").Hash.ToLower()
    Write-Output "DONE {TASK} $name $resultDigest"
}}
"""
    direct = full.replace("OVERLAY_SETUP", f"[IO.File]::WriteAllText($payload,'{payload}')")
    capture_decode = (
        "$captureStream=[IO.MemoryStream]::new([Convert]::FromBase64String($captureContent)); "
        "$captureGzip=[IO.Compression.GzipStream]::new($captureStream,[IO.Compression.CompressionMode]::Decompress); "
        f"$captureFile=[IO.File]::Create((Join-Path $work '{CAPTURE_NAME}')); $captureGzip.CopyTo($captureFile); $captureFile.Dispose(); $captureGzip.Dispose()"
    )
    direct = direct.replace("CAPTURE_SETUP", f"$captureContent='{capture_payload}'; " + capture_decode)
    command = _encode_command(direct)
    parts = ()
    prepared = direct
    if len(command) > COMMAND_LIMIT:
        overlay_parts = tuple(
            (f"overlay-{payload_digest[:16]}-{n:03d}.txt", payload[offset:offset + STAGED_PART_SIZE])
            for n, offset in enumerate(range(0, len(payload), STAGED_PART_SIZE))
        )
        capture_parts = tuple(
            (f"capture-{capture_digest[:16]}-{n:03d}.txt", capture_payload[offset:offset + STAGED_PART_SIZE])
            for n, offset in enumerate(range(0, len(capture_payload), STAGED_PART_SIZE))
        )
        parts = overlay_parts
        names = ",".join(f"'{name}'" for name, _ in overlay_parts)
        setup = (
            f"$parts=@({names})\n"
            "$content=($parts | ForEach-Object { [IO.File]::ReadAllText((Join-Path $work $_)) }) -join ''\n"
            "[IO.File]::WriteAllText($payload,$content)"
        )
        prepared = full.replace("OVERLAY_SETUP", setup)
        capture_names = ",".join(f"'{name}'" for name, _ in capture_parts)
        capture_setup = (
            f"$captureParts=@({capture_names})\n"
            "$captureContent=($captureParts | ForEach-Object { [IO.File]::ReadAllText((Join-Path $work $_)) }) -join ''\n"
            + capture_decode
        )
        prepared = prepared.replace("CAPTURE_SETUP", f"$captureContent='{capture_payload}'; " + capture_decode)
        command = _encode_command(prepared)
        if len(command) > COMMAND_LIMIT:
            parts = overlay_parts + capture_parts
            prepared = full.replace("OVERLAY_SETUP", setup).replace("CAPTURE_SETUP", capture_setup)
            command = _encode_command(prepared)
    if len(command) > COMMAND_LIMIT:
        raise ValueError(f"Windows command too long: {len(command)}")
    (WORK / "launch.ps1").write_text(prepared)
    return command, parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"), nargs="?", default="run")
    args = parser.parse_args()
    logpath = WORK / "progress.log"
    if logpath.exists() and b"START " in logpath.read_bytes():
        raise RuntimeError("A trial already started. Inspect progress.log before restarting.")
    _prepare_overlay()
    command, parts = _build_command()
    print(f"Prepared Windows command ({len(command)} encoded characters, {len(parts)} staged parts)", flush=True)
    if args.mode == "prepare":
        return
    if parts:
        _stage_payload(parts)
    for attempt in range(1, 9):
        if logpath.exists() and b"START " in logpath.read_bytes():
            raise RuntimeError("A trial already started. Inspect progress.log before restarting.")
        print(f"Opening GPU connection, attempt {attempt}", flush=True)
        cmd = _ssh_command(command, attempt)
        with logpath.open("ab") as log, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as remote:
            for line in remote.stdout:
                log.write(line)
                log.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            if (status := remote.wait()) != 255:
                raise SystemExit(status)
    raise SystemExit(255)


if __name__ == "__main__":
    main()
