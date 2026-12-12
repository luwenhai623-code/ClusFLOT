param(
    [string] $Archive = 'data/cifar-10-python.tar.gz',
    [string] $Output = 'artifacts/day4/hotfix/step14/active-direction-rerun',
    [string] $Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Archive = (Resolve-Path -LiteralPath $Archive).Path
$capture = Join-Path $PSScriptRoot 'clusflot_embedding_weight_capture.py'
if ((Get-FileHash -Algorithm SHA256 $capture).Hash.ToLower() -ne '4719b4da3b1ec59064fc8b6ca7355f0ab8b0d2e93ae9fb75e2bde6643a0110f7') { throw 'Embedding wrapper SHA mismatch' }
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
