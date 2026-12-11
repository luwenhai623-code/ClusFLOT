$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$utf8 = New-Object System.Text.UTF8Encoding($false)
$resultDir = Join-Path $PSScriptRoot 'artifacts\windows-day1'
$python = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
New-Item -ItemType Directory -Path $resultDir -Force | Out-Null
Set-Location -LiteralPath $PSScriptRoot

$environment = @'
import json
import platform
import numpy as np
import ot
import torch
import torchvision

mass = np.array([.25, .75])
target = np.array([.5, .5])
cost = np.array([[0., 3.], [2., 0.]])
plan = ot.emd(mass, target, cost)
assert np.allclose(plan.sum(axis=1), mass)
assert np.allclose(plan.sum(axis=0), target)
assert np.isclose((plan * cost).sum(), .5)
assert torch.cuda.is_available()
x = torch.tensor([2., 3.], device='cuda', requires_grad=True)
x.square().sum().backward()
assert torch.equal(x.grad.cpu(), torch.tensor([4., 6.]))
gpu = torch.cuda.get_device_properties(0)
print(json.dumps({
    'python': platform.python_version(), 'torch': torch.__version__,
    'torchvision': torchvision.__version__, 'cuda': torch.version.cuda,
    'gpu_count': torch.cuda.device_count(), 'gpu': gpu.name,
    'gpu_total_bytes': gpu.total_memory, 'compute_capability': [gpu.major, gpu.minor],
    'cuda_backward': True, 'pot': ot.__version__, 'emd_plan': plan.tolist(),
    'emd_cost': float((plan * cost).sum()),
}, indent=2))
'@ | & $python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
[IO.File]::WriteAllLines((Join-Path $resultDir 'environment.json'), [string[]]$environment, $utf8)
$environment

Push-Location (Join-Path $PSScriptRoot 'external\MSCFL')
try {
    $data = Join-Path $PSScriptRoot 'data\fashion'
    & $python -u MSCFL.py --dataset fmnist --device cuda:0 --first_train_ep 10 --epochs 5 `
        --total_rounds 5 --datadir $data --logdir $resultDir > (Join-Path $resultDir 'mscfl-console.log')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$har = & $python -m clusflot.har --archive data/uci-har.zip --device cuda
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
[IO.File]::WriteAllLines((Join-Path $resultDir 'har.json'), [string[]]$har, $utf8)
$har
