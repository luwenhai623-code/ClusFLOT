"""Freeze Step 14 exact runtime, tests and commands; --refresh-run updates live evidence only."""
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
scratch = Path('/private/tmp/clusflot-day4-diagnosis-active-direction')
old_scratch = Path('/private/tmp/clusflot-day4-diagnosis-groupnorm-drift-head')
dest = root / 'artifacts/day4/hotfix/step14/active-direction/reproducibility'
previous = root / 'artifacts/day4/hotfix/step13/groupnorm-drift-head/reproducibility'
changed = {'clusflot/core/server.py', 'clusflot/core/ot_align.py', 'run_cifar_bench.py', 'run_har_bench.py'}
trials = ('feature-r1', 'label-r1', 'drift-clusflot')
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
    starts = re.findall(r'^START active-direction ([\w-]+) ([a-f0-9]{64})$', text, re.M)
    dones = re.findall(r'^DONE active-direction ([\w-]+) ([a-f0-9]{64})$', text, re.M)
    assert starts and all(name in trials and value == digest for name, value in starts)
    assert all(name in trials for name, value in dones)
    assert len(starts) == len(dict(starts)) and len(dones) == len(dict(dones))
    assert set(dict(dones)) <= set(dict(starts))
    auxiliary = json.loads((dest / 'auxiliary.sha256.json').read_text())
    assert all(hash_path(dest / name) == value for name, value in auxiliary.items())
    capture_digest = auxiliary['clusflot_embedding_weight_capture.py']
    assert re.search(r'^VERIFIED capture ' + capture_digest + r'$', text, re.M)
    assert 'Verified baseline and patched runtime source' in text
    (dest / 'run.log').write_bytes(log)
    provenance = json.loads((dest / 'source-provenance.json').read_text())
    provenance.update(
        observed_start_source_sha256=dict(starts), observed_done_archive_sha256=dict(dones),
        run_complete=set(dict(dones)) == set(trials), run_log_sha256=hash_bytes(log),
        observed_done_archive_hash_scope='ZIP hashes reported by the worker on completion; collector verifies raw archive bytes before installation',
        runtime_worker_verified_overlay=True, runtime_worker_verified_capture_sha256=capture_digest,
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
    assert len(test_files) >= 12 and 'tests/test_active_direction.py' in test_files
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest / 'source.zip')
    shutil.copyfile(scratch / 'source.sha256', dest / 'source.sha256')
    (dest / 'source-manifest.json').write_text(json.dumps({name: hash_bytes(content) for name, content in runtime.items()}, indent=2, sort_keys=True) + '\n')
    (dest / 'source.patch').write_text(patch)
    write_tree(dest, test_files)
    (dest / 'tests-manifest.json').write_text(json.dumps({name: hash_bytes(data) for name, data in test_files.items()}, indent=2) + '\n')
    helpers = {}
    for action in ('launch', 'collect', 'repro_archive'):
        name = f'clusflot_active_direction_{action}.py'
        content = (scratch.parent / name).read_bytes()
        compile(content, name, 'exec')
        (dest / name).write_bytes(content)
        helpers[name] = hash_bytes(content)
    python = str(root / '.venv-day1/bin/python')
    test_command = ['-m', 'unittest', 'discover', '-s', 'tests', '-v']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    with TemporaryDirectory(dir='/private/tmp', prefix='clusflot-active-direction-repro-') as temp:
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
        if result.returncode or len(counts) != 1 or int(counts[0]) < 52 or not result.stdout.rstrip().endswith('OK'):
            raise ValueError('Expected at least 52 passing tests from the archived source')
        test_count = int(counts[0])
        (dest / 'tests-metadata.json').write_text(json.dumps({
            'count': test_count, 'result': 'pass', 'runtime_archive_sha256': digest,
            'test_snapshot_files': len(test_files), 'device': 'cpu',
            'command': ['python', *test_command], 'environment': json.loads(versions),
        }, indent=2) + '\n')
    auxiliary = json.loads((scratch / 'auxiliary.sha256.json').read_text())
    assert set(auxiliary) == {'clusflot_embedding_weight_capture.py'}
    for name, aux_digest in auxiliary.items():
        content = (scratch / name).read_bytes()
        assert hash_bytes(content) == aux_digest
        compile(content, name, 'exec')
        (dest / name).write_bytes(content)
    (dest / 'auxiliary.sha256.json').write_text(json.dumps(auxiliary, indent=2) + '\n')
    portable = '''param(
    [string] $Archive = 'data/cifar-10-python.tar.gz',
    [string] $Output = 'artifacts/day4/hotfix/step14/active-direction-rerun',
    [string] $Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Archive = (Resolve-Path -LiteralPath $Archive).Path
$capture = Join-Path $PSScriptRoot 'clusflot_embedding_weight_capture.py'
if ((Get-FileHash -Algorithm SHA256 $capture).Hash.ToLower() -ne 'CAPTURE_SHA256') { throw 'Embedding wrapper SHA mismatch' }
if ((Get-FileHash -Algorithm SHA256 $Archive).Hash.ToLower() -ne '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce') {
    throw 'CIFAR-10 archive SHA-256 mismatch'
}
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh output directory' }
foreach ($trial in @(
    @{Name='feature-r1'; Scenario='feature-static'; Rounds=1; Capture=$true},
    @{Name='label-r1'; Scenario='label-static'; Rounds=1; Capture=$true},
    @{Name='drift-clusflot'; Scenario='feature-drift'; Rounds=40; Capture=$false}
)) {
    $name=$trial.Name
    $scenario=$trial.Scenario
    $extra=@('--embedding-c','--alpha','0.7','--sar-lambda','0.01')
    if ($name -eq 'drift-clusflot') { $extra+=@('--active-conv1-direction','--drift-after','20') }
    $r="$Output/$scenario/clusflot/seed-42"
    $common=@('--scenario',$scenario,'--beta','0.3','--method','clusflot','--device','cuda','--seed','42','--rounds',"$($trial.Rounds)",'--groupnorm','--local-epochs','3','--batch-size','128','--optimizer','sgd','--lr','0.01','--archive',$Archive,'--output',$Output)
    if ($trial.Capture) {
        & $Python -u $capture --capture-output "$r/embedding-r1.npz" @common @extra
    } else {
        & $Python -u run_cifar_bench.py @common @extra
    }
    if ($LASTEXITCODE -ne 0) { throw "Run failed: $name" }
}
'''.replace('CAPTURE_SHA256', auxiliary['clusflot_embedding_weight_capture.py'])
    worker = (scratch / 'launch.ps1').read_text()
    for line in portable.splitlines():
        if line.strip().startswith(("@{Name=", "$extra=@(", "if ($name -eq 'drift-clusflot')")):
            assert line.strip() in worker
    portable_common = next(x for x in portable.splitlines() if x.strip().startswith('$common=@('))
    worker_common = next(x for x in worker.splitlines() if x.strip().startswith('$common=@('))
    assert portable_common.replace('$Archive', '$archive').replace("'--output',$Output", "'--output','results'") == worker_common
    (dest / 'run-command.ps1').write_text(portable)
    (dest / 'source-provenance.json').write_text(json.dumps({
        'step': 14, 'job': 'active-direction', 'runtime_archive_sha256': digest,
        'runtime_source_files': len(runtime), 'step13_base_archive_sha256': parent_digest,
        'source_delta_paths': sorted(changed), 'overlay_before_tree_sha256': overlay['before'],
        'overlay_after_tree_sha256': overlay['after'], 'source_patch_reconstructed_exact_archive_contents': True,
        'tests': 'tests-metadata.json', 'helper_sha256': helpers,
        'auxiliary_files_sha256': auxiliary,
        'auxiliary_role': 'One-round observer wrapper captures raw C inputs while returning original panel outputs unchanged; not included in the 17-file production source archive',
    }, indent=2) + '\n')
    (dest / 'README.md').write_text(f'''# Step 14 活跃坐标漂移方向与 R1 权重体检复现

[source.zip](source.zip) 保存本次训练的17个源码文件；[source.sha256](source.sha256) 和 [source-manifest.json](source-manifest.json) 分别记录ZIP与逐文件SHA-256。[source.patch](source.patch) 仅包含相对 [Step13源码](../../../step13/groupnorm-drift-head/reproducibility/source.zip) 的四个文件变更，已在独立解压副本上逐字节重建验证。

[来源记录](source-provenance.json) 和 [运行日志](run.log) 保存实际START/DONE。三组START使用同一源码SHA；辅助R1观察脚本有独立SHA，并在工作机启动训练前核验。回收器先核对DONE的结果ZIP哈希，再验证配置、轮次、首轮诊断、漂移切换和捕获NPZ哈希。

## 运行

准备官方CIFAR-10 Python归档及支持BF16的CUDA PyTorch。源码独立解压后，从解压目录执行便携命令：

```powershell
python -m zipfile -e source.zip runtime
Push-Location runtime
try {{
  & ../run-command.ps1 -Archive ../data/cifar-10-python.tar.gz -Output results
}} finally {{ Pop-Location }}
```

运行顺序：feature-static R1、label-static R1、feature-drift ClusFLOT 40轮。两个R1是原C配置的精确重放，用独立[观察脚本](clusflot_embedding_weight_capture.py)保存原始conv/head向量；它返回原panel结果不变，不以标签或旋转域真值参与训练/聚类。R1完成后离线权重诊断不会改变40轮实验配置。

共同设定：seed/protocol_seed=42、30客户端全参与、GroupNorm、SGD lr=0.01/momentum=0.9/weight_decay=0.0005、本地3 epochs、batch128、α=0.7、SAR λ=0.01、R1 Embedding C。40轮组新增 `--active-conv1-direction`：方向包含conv1/conv4/classifier，并只在本客户端SparseOTA匹配覆盖的权重及偏置坐标上计算各层余弦。R1聚类保持原C，没有采用权重体检的候选权重。R20结束后固定9人从R21切换相邻旋转域。

观察脚本、其SHA和所有传输辅助脚本与源码分开归档。工作机启动器在首START后拒绝重启，远端training.started标记阻止重复启动；回收器支持按cell收集、断点续传、ZIP全哈希及已安装原文件逐字节核对。便携复现不依赖工作机。

## 测试

源码独立解压副本与[测试快照](tests)共{len(test_files)}个测试文件、{test_count}项CPU测试通过。见[日志](tests.log)、[环境](tests-metadata.json)、[测试哈希](tests-manifest.json)。

```powershell
Copy-Item -Recurse tests runtime/tests
Push-Location runtime
try {{ python -m unittest discover -s tests -v }} finally {{ Pop-Location }}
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
