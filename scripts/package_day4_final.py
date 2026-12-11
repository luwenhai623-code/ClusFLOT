"""Offline, fail-closed Day 4 release packager and extracted-package verifier.

Only the Python standard library is used. This script does not train, fetch data,
run model tests, access the network, or change Git state. Final archives are created
only after the 15-cell audit and the archived report agree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

RUNS = PurePosixPath('artifacts/day4/final-cifar')
REPRO = RUNS / 'reproducibility'
REPORT = RUNS / 'report'
SCRIPT = 'scripts/package_day4_final.py'
AUDITOR = 'scripts/day4_final_cifar_report.py'
FIXTURE = 'scripts/fixtures/day4_step15_reference.json'
AUDIT_README = 'scripts/README-day4-final.md'
MANIFEST = 'PACKAGE-MANIFEST.json'
CIFAR_ASSET = 'ClusFLOT-Day4-CIFAR-Final.zip'
HAR_ASSET = 'ClusFLOT-Day4-HAR-Retained.zip'
COUNTS = {'all_passed': True, 'verified_cells': 15, 'verified_rounds': 600,
          'verified_client_rounds': 18000}
REPORT_FILES = ('integrity.json', 'summary.json', 'summary.csv', 'r40_by_rho.csv',
                'system_savings.csv', 'report.md')
ALLOWED_SUFFIXES = {'.py', '.json', '.jsonl', '.csv', '.md', '.txt', '.log', '.ps1',
                    '.sha256', '.toml', '.yaml', '.yml'}
BLOCKED_PARTS = {'data', 'datasets', 'dataset', 'venv', '.venv', 'env', '.env', '.git',
                 'credentials', 'secrets', '.ssh', '.aws', '.azure', '.config'}
BLOCKED_STEMS = {'credentials', 'credential', 'secrets', 'secret', 'token', 'tokens',
                 'id_rsa', 'id_ed25519', 'private_key'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def safe_name(name):
    """Use portable relative POSIX paths; reject aliases and archive traversal."""
    require(isinstance(name, str) and bool(name), 'Empty/non-string archive member')
    require('\\' not in name and ':' not in name and '\x00' not in name, f'Unsafe member: {name!r}')
    path = PurePosixPath(name)
    require(bool(path.parts) and not path.is_absolute() and not any(p in ('', '.', '..') for p in path.parts), f'Unsafe member: {name}')
    require(path.as_posix() == name, f'Non-canonical member: {name}')
    return path


def safe_file(root, name):
    relative = safe_name(str(name))
    cursor = root
    for part in relative.parts:
        cursor /= part
        require(not cursor.is_symlink(), f'Symlink not permitted in release inputs: {name}')
    require(cursor.is_file(), f'Missing regular file: {name}')
    require(cursor.resolve().is_relative_to(root.resolve()), f'Path escapes repository: {name}')
    return cursor


def content_policy(name):
    path = safe_name(name)
    lowered = [p.lower() for p in path.parts]
    require(not any(p.startswith('.') or p in BLOCKED_PARTS for p in lowered), f'Private/data/environment path excluded: {name}')
    require(path.stem.lower() not in BLOCKED_STEMS, f'Credential filename excluded: {name}')
    allowed_zip = path == REPRO / 'source.zip'
    require(path.suffix.lower() in ALLOWED_SUFFIXES or allowed_zip, f'Unapproved artifact type: {name}')


def validate_output(repo, output):
    repo, output = repo.resolve(), output.resolve()
    require(output != repo and not output.is_relative_to(repo), 'Output must be outside the repository to prevent recursive archives')
    require(not output.exists() or output.is_dir(), 'Output must be a directory')
    for filename in (CIFAR_ASSET, HAR_ASSET, 'SHA256SUMS'):
        require(not (output / filename).exists(), f'Refusing to overwrite existing asset: {output / filename}')
    return output


def tree_files(repo, relative, excluded=()):
    base = repo / relative
    require(base.is_dir() and not base.is_symlink(), f'Missing/linked tree: {relative}')
    for current, dirs, files in os.walk(base, followlinks=False):
        current = Path(current)
        for name in list(dirs):
            child = current / name
            if name == '__pycache__' or child == base / 'har-retained' or name in excluded:
                dirs.remove(name)
                continue
            require(not child.is_symlink(), f'Linked directory excluded: {child}')
        for name in sorted(files):
            if name.endswith(('.pyc', '.pyo')) or name == '.DS_Store':
                continue
            relative_file = (current / name).relative_to(repo).as_posix()
            content_policy(relative_file)
            yield relative_file, safe_file(repo, relative_file).read_bytes()


def source_payload(repo):
    manifest = json.loads(safe_file(repo, REPRO / 'source-manifest.json').read_bytes())
    require(len(manifest) == 17, 'Expected exactly 17 frozen runtime source files')
    payload = {}
    with ZipFile(safe_file(repo, REPRO / 'source.zip')) as archive:
        members = archive.infolist()
        require(len(members) == len({m.filename for m in members}) == 17, 'Source ZIP has duplicates or wrong file count')
        require({m.filename for m in members} == set(manifest), 'Source ZIP/member manifest mismatch')
        for member in members:
            name = member.filename
            content_policy(name)
            require(not member.is_dir() and not stat.S_ISLNK(member.external_attr >> 16), f'Invalid source ZIP member: {name}')
            require(name.endswith('.py') and (name.startswith('clusflot/') or name in ('run_cifar_bench.py', 'run_har_bench.py', 'run_har_smoke.py')), f'Unexpected runtime path: {name}')
            data = archive.read(member)
            require(digest(data) == manifest[name], f'Frozen source SHA mismatch: {name}')
            require(safe_file(repo, name).read_bytes() == data, f'Repository runtime differs from actual training ZIP: {name}')
            payload[name] = data
    return payload, manifest


def test_snapshot(repo):
    manifest = json.loads(safe_file(repo, REPRO / 'tests-manifest.json').read_bytes())
    metadata = json.loads(safe_file(repo, REPRO / 'tests-metadata.json').read_bytes())
    require(metadata['result'] == 'pass' and metadata['test_snapshot_files'] == len(manifest), 'Frozen test snapshot not marked passing')
    require(metadata['runtime_archive_sha256'] == digest(safe_file(repo, REPRO / 'source.zip').read_bytes()), 'Tests refer to another runtime ZIP')
    for name, expected in manifest.items():
        require(safe_name(name).parts[0] == 'tests', f'Unexpected frozen test path: {name}')
        original = safe_file(repo, name).read_bytes()
        archived = safe_file(repo, REPRO / name).read_bytes()
        require(original == archived and digest(original) == expected, f'Test snapshot mismatch: {name}')
    return manifest


def verify_counts(integrity):
    for name, expected in COUNTS.items():
        require(integrity.get(name) == expected, f'Incomplete/failed report: {name}')
    require(integrity.get('all_passed') is True, 'Integrity must explicitly be true')
    require(len(integrity.get('raw_sha256', {})) == 60, 'Expected 60 raw log/config files')


def audit_report(repo):
    """Recompute audit into a disposable folder; do not edit the archived report."""
    old = json.loads(safe_file(repo, REPORT / 'integrity.json').read_bytes())
    verify_counts(old)
    with tempfile.TemporaryDirectory(prefix='clusflot-package-audit-') as temporary:
        command = [sys.executable, str(safe_file(repo, AUDITOR)), '--runs', str(repo / RUNS),
                   '--output', temporary, '--reference-fixture', str(safe_file(repo, FIXTURE))]
        completed = subprocess.run(command, cwd=repo, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                                   capture_output=True, text=True)
        require(completed.returncode == 0, 'Independent audit failed:\n' + completed.stdout[-2000:] + completed.stderr[-2000:])
        fresh = json.loads((Path(temporary) / 'integrity.json').read_bytes())
        verify_counts(fresh)
        for name in REPORT_FILES:
            generated = (Path(temporary) / name).read_bytes()
            archived = safe_file(repo, REPORT / name).read_bytes()
            require(generated == archived, f'Archived report differs from fresh audit: {name}; rebuild report with the reference fixture')
    return fresh


def package_readme():
    return b'''# Day 4 frozen CIFAR-10 release\n\nThis package contains the verified seed=42, five-method/three-scenario CIFAR-10\ncomparison: 15 logical cells, 600 rounds, 18,000 client-round records. Feature\npairs reuse R1-20; actual training accounts for 500 rounds and 15,000 client-rounds.\nResults are single-seed comparisons, not statistical-significance claims.\n\nRun the self-contained audit after extracting, using Python 3.10+ standard library:\n\n```bash\npython3 scripts/package_day4_final.py --verify-extracted .\n```\n\nThis verifies all package file hashes, the 17 runtime sources against source.zip,\nthe archived test snapshot, and recomputes the 15-cell report (including the\ncompact Step 15 reference check). It does not train or execute model tests.\nSee scripts/README-day4-final.md for the direct audit command.\n\nResults and caveats: artifacts/day4/final-cifar/report/report.md\nProtocol: artifacts/day4/final-cifar/protocol-review.md\nEnvironment and original test evidence: artifacts/day4/final-cifar/reproducibility/\nWhen present, requirements-day4-cuda.txt records the actual CUDA runtime;\nthe CPU-only historical test environment is not the CUDA dependency list.\n\nAll repository tests are included. The frozen 63-test evidence applies only to the\nrecorded test snapshot; additional report/packaging tests are separately hashed.\nRe-running model tests needs the recorded scientific Python dependencies.\n\nNo datasets, trained weights, virtual environments, credentials, or HAR results\nare bundled here. The separate HAR asset retains historical results and its own\noriginal protocol/source provenance; it was not re-run with this CIFAR commit.\nPACKAGE-MANIFEST.json hashes every other package file; it does not hash itself.\n'''


def gather_payload(repo):
    payload, runtime = source_payload(repo)
    frozen_tests = test_snapshot(repo)
    for name, data in tree_files(repo, Path('tests')):
        payload[name] = data
    for name in (AUDITOR, FIXTURE, AUDIT_README, SCRIPT):
        content_policy(name)
        payload[name] = safe_file(repo, name).read_bytes()
    for name, data in tree_files(repo, Path(RUNS)):
        require(name not in payload, f'Duplicate package entry: {name}')
        payload[name] = data
    if (repo / 'requirements-day4-cuda.txt').exists():
        payload['requirements-day4-cuda.txt'] = safe_file(repo, 'requirements-day4-cuda.txt').read_bytes()
    payload['README.md'] = package_readme()
    return payload, runtime, frozen_tests


def write_zip(path, payload):
    with ZipFile(path, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(payload.items()):
            safe_name(name)
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def verify_extracted(repo):
    repo = repo.resolve()
    manifest = json.loads(safe_file(repo, MANIFEST).read_bytes())
    require(manifest['status'] == 'verified_complete', 'Package not verified complete')
    verify_counts(manifest['audit_counts'])
    require(MANIFEST not in manifest['files'], 'Package manifest cannot hash itself')
    for name, expected in manifest['files'].items():
        content_policy(name)
        data = safe_file(repo, name).read_bytes()
        require(digest(data) == expected['sha256'] and len(data) == expected['bytes'], f'Package file changed: {name}')
    _, runtime = source_payload(repo)
    require(runtime == manifest['runtime_source_sha256'], 'Runtime source manifest changed')
    require(test_snapshot(repo) == manifest['frozen_test_snapshot_sha256'], 'Frozen test manifest changed')
    integrity = audit_report(repo)
    return {'status': 'verified_complete', **{key: integrity[key] for key in COUNTS},
            'files_sha256_verified': len(manifest['files'])}


def safe_extract(archive_path, destination):
    """Extract only validated regular files, never archive-supplied paths/links."""
    with ZipFile(archive_path) as archive:
        members = archive.infolist()
        require(len(members) == len({m.filename for m in members}), 'Duplicate ZIP members')
        for member in members:
            relative = safe_name(member.filename)
            require(not member.is_dir() and not stat.S_ISLNK(member.external_attr >> 16), 'Non-regular ZIP entry')
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))


def build(repo, output):
    repo = repo.resolve()
    output = validate_output(repo, output)
    integrity = audit_report(repo)  # Fail before creating output if any run/report is incomplete.
    payload, runtime, tests = gather_payload(repo)
    manifest = {'status': 'verified_complete', 'scope': 'CIFAR-10 final; historical HAR is a separate asset',
                'audit_counts': {**{key: integrity[key] for key in COUNTS}, 'raw_sha256': integrity['raw_sha256']},
                'source_commit': integrity['source_provenance']['source_commit'],
                'runtime_source_sha256': runtime, 'frozen_test_snapshot_sha256': tests,
                'packaged_test_sha256': {n: digest(data) for n, data in payload.items() if n.startswith('tests/')},
                'files': {n: {'sha256': digest(data), 'bytes': len(data)} for n, data in sorted(payload.items())}}
    payload[MANIFEST] = encoded(manifest)
    har_manifest = json.loads(safe_file(repo, RUNS / 'har-retained/manifest.json').read_bytes())
    require(har_manifest['status'] == 'complete' and har_manifest['complete_cells'] == 35, 'Historical HAR incomplete')
    har_name = safe_name(har_manifest['package']['path'])
    require(len(har_name.parts) == 1, 'HAR package must be a direct filename')
    har = safe_file(repo, RUNS / 'har-retained' / har_name).read_bytes()
    require(digest(har) == har_manifest['package']['sha256'] and len(har) == har_manifest['package']['bytes'], 'HAR asset differs from verified retained ZIP')
    with tempfile.TemporaryDirectory(prefix='clusflot-release-stage-') as temporary:
        stage = Path(temporary)
        write_zip(stage / CIFAR_ASSET, payload)
        extracted = stage / 'extracted'
        safe_extract(stage / CIFAR_ASSET, extracted)
        verify_extracted(extracted)
        (stage / HAR_ASSET).write_bytes(har)  # Copy byte-for-byte; never rewrite historical members.
        with ZipFile(stage / HAR_ASSET) as archive:
            require(archive.testzip() is None, 'Historical HAR ZIP CRC failure')
        sums = ''.join(f'{digest((stage / n).read_bytes())}  {n}\n' for n in (CIFAR_ASSET, HAR_ASSET))
        (stage / 'SHA256SUMS').write_text(sums)
        # Recheck destination after the audit. No file is published until both archives pass.
        validate_output(repo, output)
        output.mkdir(parents=True, exist_ok=True)
        for name in (CIFAR_ASSET, HAR_ASSET, 'SHA256SUMS'):
            shutil.copy2(stage / name, output / name)
    return {'status': 'verified_complete', 'output': str(output),
            'assets': {name: {'bytes': (output / name).stat().st_size,
                              'sha256': digest((output / name).read_bytes())}
                       for name in (CIFAR_ASSET, HAR_ASSET)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, help='Complete source/results worktree')
    parser.add_argument('--output', type=Path, help='New asset destination outside the repository')
    parser.add_argument('--verify-extracted', type=Path, metavar='DIRECTORY', help='Audit an extracted CIFAR package only')
    args = parser.parse_args()
    if args.verify_extracted is not None:
        if args.repo or args.output:
            parser.error('--verify-extracted cannot be combined with --repo/--output')
        result = verify_extracted(args.verify_extracted)
    else:
        if args.repo is None or args.output is None:
            parser.error('Packaging requires --repo and --output')
        result = build(args.repo, args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
