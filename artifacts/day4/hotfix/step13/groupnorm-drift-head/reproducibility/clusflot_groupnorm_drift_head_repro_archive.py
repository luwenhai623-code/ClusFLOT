"""Freeze Step 13 exact runtime, tests and commands; --refresh-run updates live evidence only."""
import argparse
from difflib import unified_diff
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

root = Path.cwd()
scratch = Path('/private/tmp/clusflot-day4-diagnosis-groupnorm-drift-head')
old_scratch = Path('/private/tmp/clusflot-day4-diagnosis-groupnorm-r1-40')
dest = root / 'artifacts/day4/hotfix/step13/groupnorm-drift-head/reproducibility'
previous = root / 'artifacts/day4/hotfix/step12/groupnorm-r1-40/reproducibility'
changed = {'clusflot/core/server.py', 'run_cifar_bench.py', 'run_har_bench.py'}
trials = ('drift-clusflot', 'drift-heterofl', 'label-head')
hash_bytes = lambda data: hashlib.sha256(data).hexdigest()
hash_path = lambda path: hash_bytes(path.read_bytes())


def read_source(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == 17
        assert all(not name.startswith('/') and '..' not in Path(name).parts and name.endswith('.py') for name in names)
        return {name: archive.read(name) for name in names}


def write_tree(folder, files):
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def refresh_run():
    digest = (dest / 'source.sha256').read_text().strip()
    assert hash_path(dest / 'source.zip') == hash_path(scratch / 'source.zip') == digest
    log = (scratch / 'progress.log').read_bytes()
    text = log.decode('utf-8', errors='replace').replace('\r\n', '\n')
    starts = re.findall(r'^START groupnorm-drift-head ([\w-]+) ([a-f0-9]{64})$', text, re.M)
    dones = re.findall(r'^DONE groupnorm-drift-head ([\w-]+) ([a-f0-9]{64})$', text, re.M)
    assert starts and all(name in trials and value == digest for name, value in starts)
    assert all(name in trials for name, value in dones)
    assert len(starts) == len(dict(starts)) and len(dones) == len(dict(dones))
    assert set(dict(dones)) <= set(dict(starts))
    (dest / 'run.log').write_bytes(log)
    provenance = json.loads((dest / 'source-provenance.json').read_text())
    provenance.update(
        observed_start_source_sha256=dict(starts), observed_done_archive_sha256=dict(dones),
        run_complete=set(dict(dones)) == set(trials), run_log_sha256=hash_bytes(log),
        observed_done_archive_hash_scope='ZIP hashes reported by the worker on completion; collector verifies raw archive bytes before installation',
    )
    (dest / 'source-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Refreshed live run evidence: {len(starts)} START, {len(dones)} DONE')


def freeze():
    source = scratch / 'source.zip'
    parent_source = previous / 'source.zip'
    digest = hash_path(source)
    parent_digest = hash_path(parent_source)
    assert digest == (scratch / 'source.sha256').read_text().strip()
    assert parent_digest == hash_path(old_scratch / 'source.zip') == (previous / 'source.sha256').read_text().strip()
    original, runtime = read_source(parent_source), read_source(source)
    assert original.keys() == runtime.keys()
    assert {name for name in runtime if runtime[name] != original[name]} == changed
    assert all((root / name).read_bytes() == content for name, content in runtime.items())
    overlay = json.loads((scratch / 'changes.json').read_text())
    assert set(overlay['changes']) == changed and list(runtime) == overlay['files']
    def source_tree_digest(bundle):
        verify = hashlib.sha256()
        for name in overlay['files']:
            verify.update(name.encode('utf-8') + b'\0' + hashlib.sha256(bundle[name]).digest())
        return verify.hexdigest()
    assert source_tree_digest(original) == overlay['before'] and source_tree_digest(runtime) == overlay['after']
    for name, edits in overlay['changes'].items():
        lines = original[name].decode('utf-8').splitlines(keepends=True)
        for left, right, replacement in reversed(edits):
            lines[left:right] = replacement
        assert ''.join(lines).encode('utf-8') == runtime[name]
    patch = ''.join(
        line for name in sorted(changed)
        for line in unified_diff(original[name].decode('utf-8').splitlines(keepends=True),
                                runtime[name].decode('utf-8').splitlines(keepends=True),
                                fromfile='a/' + name, tofile='b/' + name)
    )
    test_files = {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted((root / 'tests').glob('test_*.py'))}
    assert len(test_files) >= 11 and 'tests/test_round1_embedding_c.py' in test_files
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest / 'source.zip')
    shutil.copyfile(scratch / 'source.sha256', dest / 'source.sha256')
    (dest / 'source-manifest.json').write_text(json.dumps({name: hash_bytes(content) for name, content in runtime.items()}, indent=2, sort_keys=True) + '\n')
    (dest / 'source.patch').write_text(patch)
    write_tree(dest, test_files)
    (dest / 'tests-manifest.json').write_text(json.dumps({name: hash_bytes(data) for name, data in test_files.items()}, indent=2) + '\n')
    helpers = {}
    for action in ('launch', 'collect', 'repro_archive'):
        name = f'clusflot_groupnorm_drift_head_{action}.py'
        content = (scratch.parent / name).read_bytes()
        compile(content, name, 'exec')
        (dest / name).write_bytes(content)
        helpers[name] = hash_bytes(content)
    python = str(root / '.venv-day1/bin/python')
    test_command = ['-m', 'unittest', 'discover', '-s', 'tests', '-v']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    with TemporaryDirectory(dir='/private/tmp', prefix='clusflot-gn-drift-head-repro-') as temp:
        exact = Path(temp) / 'exact'
        reconstructed = Path(temp) / 'parent'
        write_tree(exact, runtime | test_files)
        write_tree(reconstructed, original)
        subprocess.run(['git', 'apply', str(dest / 'source.patch')], cwd=reconstructed, capture_output=True, check=True)
        assert all((reconstructed / name).read_bytes() == content for name, content in runtime.items())
        versions = subprocess.check_output([python, '-c',
            'import json,sys,platform,torch,numpy,scipy,sklearn,ot;print(json.dumps(dict(python=sys.version.split()[0],system=platform.system(),machine=platform.machine(),torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__,scikit_learn=sklearn.__version__,pot=ot.__version__)))'
        ], cwd=exact, env=env, text=True)
        result = subprocess.run([python, *test_command], cwd=exact, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, check=False)
        (dest / 'tests.log').write_text(
            'Source: source.zip (clean extraction)\n'
            f'Source SHA-256: {digest}\n'
            'Command: python -m unittest discover -s tests -v\n'
            'Environment: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1\n'
            'Device: CPU\n\n' + result.stdout
        )
        counts = re.findall(r'^Ran (\d+) tests in ', result.stdout, re.M)
        if result.returncode or len(counts) != 1 or int(counts[0]) < 47 or not result.stdout.rstrip().endswith('OK'):
            raise ValueError('Expected at least 47 passing tests from the archived source')
        test_count = int(counts[0])
        (dest / 'tests-metadata.json').write_text(json.dumps({
            'count': test_count, 'result': 'pass', 'runtime_archive_sha256': digest,
            'test_snapshot_files': len(test_files), 'device': 'cpu',
            'command': ['python', *test_command], 'environment': json.loads(versions),
        }, indent=2) + '\n')
    portable = '''param(
    [string] $Archive = 'data/cifar-10-python.tar.gz',
    [string] $Output = 'artifacts/day4/hotfix/step13/groupnorm-drift-head-rerun',
    [string] $Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Archive = (Resolve-Path -LiteralPath $Archive).Path
$archiveHash = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash.ToLower()
if ($archiveHash -ne '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce') {
    throw 'CIFAR-10 archive SHA-256 mismatch'
}
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh output directory' }
foreach ($trial in @(
    @{Name='drift-clusflot'; Scenario='feature-drift'; Method='clusflot'},
    @{Name='drift-heterofl'; Scenario='feature-drift'; Method='heterofl'},
    @{Name='label-head'; Scenario='label-static'; Method='clusflot'}
)) {
    $name=$trial.Name
    $scenario=$trial.Scenario
    $method=$trial.Method
    $extra=@()
    if ($name -eq 'drift-clusflot') { $extra=@('--embedding-c','--alpha','0.7','--sar-lambda','0.01') }
    if ($name -eq 'label-head') { $extra=@('--embedding-classifier-only','--alpha','0.7','--sar-lambda','0.01') }
    if ($scenario -eq 'feature-drift') { $extra+=@('--drift-after','20') }
    & $Python -u run_cifar_bench.py --scenario $scenario --beta 0.3 --method $method --device cuda --seed 42 --rounds 40 --groupnorm --local-epochs 3 --batch-size 128 --optimizer sgd --lr 0.01 --archive $Archive --output $Output @extra
    if ($LASTEXITCODE -ne 0) { throw "Run failed: $name" }
}
'''
    worker = (scratch / 'launch.ps1').read_text()
    worker_command = next(line.strip() for line in worker.splitlines() if line.lstrip().startswith('& $python -u run_cifar_bench.py '))
    clean_command = next(line.strip() for line in portable.splitlines() if line.lstrip().startswith('& $Python -u run_cifar_bench.py '))
    assert worker_command.split(' --archive ')[0].lower() == clean_command.split(' --archive ')[0].lower()
    for line in portable.splitlines():
        if line.strip().startswith(('if ($name -eq ', 'if ($scenario -eq ')):
            assert line.strip() in worker
    (dest / 'run-command.ps1').write_text(portable)
    (dest / 'source-provenance.json').write_text(json.dumps({
        'step': 13, 'job': 'groupnorm-drift-head', 'runtime_archive_sha256': digest,
        'runtime_source_files': len(runtime), 'step12_base_archive_sha256': parent_digest,
        'source_delta_paths': sorted(changed), 'overlay_before_tree_sha256': overlay['before'],
        'overlay_after_tree_sha256': overlay['after'], 'source_patch_reconstructed_exact_archive_contents': True,
        'tests': 'tests-metadata.json', 'helper_sha256': helpers,
    }, indent=2) + '\n')
    (dest / 'README.md').write_text(f'''# Step 13 GroupNorm 漂移与分类头消融复现

[source.zip](source.zip) 保存本次训练的 17 个源码文件；[source.sha256](source.sha256) 和 [source-manifest.json](source-manifest.json) 分别记录 ZIP 与逐文件 SHA-256。[source.patch](source.patch) 仅包含相对 [Step 12 运行源码](../../../step12/groupnorm-r1-40/reproducibility/source.zip) 的三个文件变更。补丁已在 Step 12 独立解压副本上验证，所得 17 文件与本次 ZIP 的内容逐字节一致。

[来源记录](source-provenance.json) 和 [运行日志](run.log) 按已观测到的 START/DONE 保存进度；`run_complete` 仅在三组均有 DONE 时为 true。这里的源码包与每次 START 的 SHA-256 必须相同。结果回收先核对 DONE 的 ZIP SHA-256，再校验配置、40 轮完整性、首轮诊断和 R21 的漂移切换。

## 复现实验

准备 CIFAR-10 官方 Python 数据归档和支持 BF16 的 PyTorch CUDA 环境。解压源码，从解压目录运行 [run-command.ps1](run-command.ps1)。命令校验数据归档 SHA-256，并要求新的输出目录。

```powershell
python -m zipfile -e source.zip runtime
Push-Location runtime
try {{
  & ../run-command.ps1 -Archive ../data/cifar-10-python.tar.gz -Output results
}} finally {{
  Pop-Location
}}
```

试验顺序为 `drift-clusflot`（feature-drift / ClusFLOT）、`drift-heterofl`（feature-drift / HeteroFL）、`label-head`（label-static / ClusFLOT）。每组 40 轮，训练种子与协议种子均为 42，每轮 30 个客户端全参与；统一使用 GroupNorm、SGD、学习率 0.01、动量 0.9、权重衰减 0.0005、本地 3 个 epoch、批大小 128。标签偏斜为 Dirichlet β=0.3。漂移在第 20 轮结束后发生，9 个固定客户端从 R21 使用 `(old+1)%3` 的旋转域。

ClusFLOT 均使用 `--alpha 0.7 --sar-lambda 0.01`。漂移组用 `--embedding-c`，仅 R1 用 C 分簇；分类头消融组用 `--embedding-classifier-only`，仅移除 C 的卷积分支，完整保留同一稀疏 OT 对齐、分类头全局中心化和 L2 归一化后的 2570 维分支，区别于 Step 11A 的原始 head-only。两组均复用 R1 聚合对齐，按簇执行 SparseOTA，后续缓存、漂移检测和迁移逻辑相同。HeteroFL 使用固定通道前缀，命令不传 alpha/SAR 参数。

[启动器](clusflot_groupnorm_drift_head_launch.py) 与 [回收器](clusflot_groupnorm_drift_head_collect.py) 保存工作机传输流程。启动器在首个 START 后拒绝重启，工作机的 `training.started` 标记也防止重复启动。回收器支持已完成单组提前收集、断块续传、全包 SHA-256 校验与已安装文件逐字节核对。另行复现使用上面的便携命令。

## 源码验证

用源码包的独立解压副本运行 [测试快照](tests)，{len(test_files)} 个测试文件、{test_count} 项 CPU 测试全部通过。[测试日志](tests.log)、[环境记录](tests-metadata.json) 与 [测试文件哈希](tests-manifest.json) 可供核对。

```powershell
Copy-Item -Recurse tests runtime/tests
Push-Location runtime
try {{
  python -m unittest discover -s tests -v
}} finally {{
  Pop-Location
}}
```
''')
    refresh_run()
    print(f'{len(runtime)} runtime files, {len(changed)} changed, {len(test_files)} test files, {test_count} tests passed')
    print(f'Source archive SHA-256: {digest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-run', action='store_true')
    args = parser.parse_args()
    refresh_run() if args.refresh_run else freeze()
