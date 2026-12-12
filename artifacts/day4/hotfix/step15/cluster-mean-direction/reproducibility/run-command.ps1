param(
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
