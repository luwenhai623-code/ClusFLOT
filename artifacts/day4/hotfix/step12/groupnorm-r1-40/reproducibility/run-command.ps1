param(
    [string] $Archive = 'data/cifar-10-python.tar.gz',
    [string] $Output = 'artifacts/day4/hotfix/step12/groupnorm-r1-rerun',
    [string] $Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Archive = (Resolve-Path -LiteralPath $Archive).Path
$archiveHash = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash.ToLower()
if ($archiveHash -ne '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce') {
    throw 'CIFAR-10 archive SHA-256 mismatch'
}
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh output directory' }

foreach ($scenario in @('feature-static','label-static')) {
    foreach ($method in @('clusflot','heterofl')) {
        $extra=@()
        if ($method -eq 'clusflot') { $extra=@('--embedding-c','--alpha','0.7','--sar-lambda','0.01') }
        & $Python -u run_cifar_bench.py --scenario $scenario --beta 0.3 --method $method --device cuda --seed 42 --rounds 40 --groupnorm --local-epochs 3 --batch-size 128 --optimizer sgd --lr 0.01 --archive $Archive --output $Output @extra
        if ($LASTEXITCODE -ne 0) { throw "Run failed: $scenario/$method" }
    }
}
