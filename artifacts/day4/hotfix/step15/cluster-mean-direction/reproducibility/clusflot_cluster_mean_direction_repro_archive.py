"""Freeze Step 15 exact runtime, tests and commands; --refresh-run updates live evidence only."""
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
scratch = Path('/private/tmp/clusflot-day4-diagnosis-cluster-mean-direction')
old_scratch = Path('/private/tmp/clusflot-day4-diagnosis-active-direction')
dest = root / 'artifacts/day4/hotfix/step15/cluster-mean-direction/reproducibility'
previous = root / 'artifacts/day4/hotfix/step14/active-direction/reproducibility'
changed = {'clusflot/core/server.py', 'run_cifar_bench.py', 'run_har_bench.py'}
trials = ('drift-clusflot',)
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
    starts = re.findall(r'^START cluster-mean-direction ([\w-]+) ([a-f0-9]{64})$', text, re.M)
    dones = re.findall(r'^DONE cluster-mean-direction ([\w-]+) ([a-f0-9]{64})$', text, re.M)
    assert starts and all(name in trials and value == digest for name, value in starts)
    assert all(name in trials for name, value in dones)
    assert len(starts) == len(dict(starts)) and len(dones) == len(dict(dones))
    assert set(dict(dones)) <= set(dict(starts))
    assert 'Verified baseline and patched runtime source' in text
    (dest / 'run.log').write_bytes(log)
    provenance = json.loads((dest / 'source-provenance.json').read_text())
    provenance.update(
        observed_start_source_sha256=dict(starts), observed_done_archive_sha256=dict(dones),
        run_complete=set(dict(dones)) == set(trials), run_log_sha256=hash_bytes(log),
        observed_done_archive_hash_scope='ZIP hashes reported by the worker on completion; collector verifies raw archive bytes before installation',
        runtime_worker_verified_overlay=True,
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
    assert len(test_files) >= 14 and 'tests/test_cluster_mean_direction.py' in test_files
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest / 'source.zip')
    shutil.copyfile(scratch / 'source.sha256', dest / 'source.sha256')
    (dest / 'source-manifest.json').write_text(json.dumps({name: hash_bytes(content) for name, content in runtime.items()}, indent=2, sort_keys=True) + '\n')
    (dest / 'source.patch').write_text(patch)
    write_tree(dest, test_files)
    (dest / 'tests-manifest.json').write_text(json.dumps({name: hash_bytes(data) for name, data in test_files.items()}, indent=2) + '\n')
    helpers = {}
    for action in ('launch', 'collect', 'repro_archive'):
        name = f'clusflot_cluster_mean_direction_{action}.py'
        content = (scratch.parent / name).read_bytes()
        compile(content, name, 'exec')
        (dest / name).write_bytes(content)
        helpers[name] = hash_bytes(content)
    python = str(root / '.venv-day1/bin/python')
    test_command = ['-m', 'unittest', 'discover', '-s', 'tests', '-v']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    with TemporaryDirectory(dir='/private/tmp', prefix='clusflot-cluster-mean-direction-repro-') as temp:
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
        if result.returncode or len(counts) != 1 or int(counts[0]) < 58 or not result.stdout.rstrip().endswith('OK'):
            raise ValueError('Expected at least 58 passing tests from the archived source')
        test_count = int(counts[0])
        (dest / 'tests-metadata.json').write_text(json.dumps({
            'count': test_count, 'result': 'pass', 'runtime_archive_sha256': digest,
            'test_snapshot_files': len(test_files), 'device': 'cpu',
            'command': ['python', *test_command], 'environment': json.loads(versions),
        }, indent=2) + '\n')
    portable = """param(
    [string] $Archive = 'data/cifar-10-python.tar.gz',
    [string] $Output = 'artifacts/day4/hotfix/step15/cluster-mean-direction-rerun',
    [string] $Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Archive = (Resolve-Path -LiteralPath $Archive).Path
if ((Get-FileHash -Algorithm SHA256 $Archive).Hash.ToLower() -ne '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce') {
    throw 'CIFAR-10 archive SHA-256 mismatch'
}
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh output directory' }
foreach ($trial in @(
    @{Name='drift-clusflot'; Scenario='feature-drift'; Method='clusflot'}
)) {
    $name=$trial.Name
    $scenario=$trial.Scenario
    $method=$trial.Method
    $extra=@('--embedding-c','--active-conv1-direction','--cluster-mean-direction','--alpha','0.7','--sar-lambda','0.01','--drift-after','20')
    & $Python -u run_cifar_bench.py --scenario $scenario --beta 0.3 --method $method --device cuda --seed 42 --rounds 40 --groupnorm --local-epochs 3 --batch-size 128 --optimizer sgd --lr 0.01 --archive $Archive --output $Output @extra
    if ($LASTEXITCODE -ne 0) { throw "Run failed: $name" }
}
"""
    worker = (scratch / 'launch.ps1').read_text()
    for line in portable.splitlines():
        if line.strip().startswith(("@{Name=", "$extra=@(")):
            assert line.strip() in worker
    portable_command = next(x for x in portable.splitlines() if x.strip().startswith('& $Python -u'))
    worker_command = next(x for x in worker.splitlines() if x.strip().startswith('& $python -u'))
    assert portable_command.replace('$Python','$python').replace('$Archive','$archive').replace('--output $Output','--output results') == worker_command
    (dest / 'run-command.ps1').write_text(portable)
    (dest / 'source-provenance.json').write_text(json.dumps({
        'step': 15, 'job': 'cluster-mean-direction', 'runtime_archive_sha256': digest,
        'runtime_source_files': len(runtime), 'step14_base_archive_sha256': parent_digest,
        'source_delta_paths': sorted(changed), 'overlay_before_tree_sha256': overlay['before'],
        'overlay_after_tree_sha256': overlay['after'], 'source_patch_reconstructed_exact_archive_contents': True,
        'tests': 'tests-metadata.json', 'helper_sha256': helpers,
    }, indent=2) + '\n')
    (dest / 'README.md').write_text(f"""# Step 15 等权簇均值方向单因素对照复现

[source.zip](source.zip)保存本次40轮运行的17个源码文件。[source.sha256](source.sha256)、[source-manifest.json](source-manifest.json)记录ZIP与逐文件SHA-256；[source.patch](source.patch)仅涉及相对[Step14源码](../../../step14/active-direction/reproducibility/source.zip)的3个文件，已从独立解压副本逐字节重建验证。

[来源记录](source-provenance.json)、[运行日志](run.log)记录实际START/DONE和源码/结果ZIP哈希。启动器在首START之后及远端training.started存在时拒绝重启，回收器支持断点续传、整包SHA与已安装文件逐字节核对。便携复现不依赖原工作机。

## 运行

准备官方CIFAR-10 Python归档和支持BF16的CUDA PyTorch。独立解压源码并执行：

```powershell
python -m zipfile -e source.zip runtime
Push-Location runtime
try {{
    & ../run-command.ps1 -Archive ../data/cifar-10-python.tar.gz -Output results
}} finally {{ Pop-Location }}
```

仅运行feature-drift、ClusFLOT、seed/protocol_seed=42、40轮、30客户端全参与；R20结束后固定9人在R21切换相邻旋转域。保持GroupNorm、Sparse OTA、R1 Embedding C 0.5:0.5、α=0.7、SAR λ=0.01、SGD lr=0.01/momentum=0.9/weight_decay=0.0005、本地3 epochs、batch128。

与Step14相比唯一算法变化是 `--cluster-mean-direction`：当当前簇模型数大于1时，以本轮聚合前各簇的等权均值替代初始模型作为方向基准；source和每个candidate都使用相同冻结均值，仍在各候选簇自己的Sparse OTA活跃坐标上计算conv1/conv4/classifier三层等权余弦。R1单模型回退到初始锚点，首轮聚类保持原样。

本次没有R1权重重放、没有新权重搜索或其他方法训练。原始日志用于验证R1重现、每轮均值基准、检测/迁移、漂移恢复与非漂移客户端影响；单种子结果不自动证明残差具有域语义。

## 测试

[source.zip](source.zip)独立解压副本和[测试快照](tests)含{len(test_files)}个测试文件、{test_count}项CPU测试通过。见[测试日志](tests.log)、[环境与命令](tests-metadata.json)、[测试文件哈希](tests-manifest.json)。

```powershell
Copy-Item -Recurse tests runtime/tests
Push-Location runtime
try {{ python -m unittest discover -s tests -v }} finally {{ Pop-Location }}
```
""")
    refresh_run()
    print(f'{len(runtime)} runtime files, {len(changed)} changed, {len(test_files)} test files, {test_count} tests passed')
    print(f'Source archive SHA-256: {digest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-run', action='store_true')
    args = parser.parse_args()
    refresh_run() if args.refresh_run else freeze()
