param([string] $Archive='data/cifar-10-python.tar.gz',[string] $Output='day4-final-rerun',[string] $Python='python')
$ErrorActionPreference='Stop'
$Archive=(Resolve-Path -LiteralPath $Archive).Path
if ((Get-FileHash -Algorithm SHA256 $Archive).Hash.ToLower() -ne '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce') {throw 'Dataset SHA mismatch'}
if (Test-Path -LiteralPath $Output) {throw 'Choose a fresh output directory'}
& $Python -u run_cifar_bench.py '--scenario' 'feature-pair' '--method' 'clusflot' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output '--embedding-c' '--active-conv1-direction' '--cluster-mean-direction' '--alpha' '0.7' '--sar-lambda' '0.01'
if ($LASTEXITCODE -ne 0) {throw 'Failed: feature-pair-clusflot'}
& $Python -u run_cifar_bench.py '--scenario' 'label-static' '--method' 'clusflot' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output '--embedding-c' '--active-conv1-direction' '--cluster-mean-direction' '--alpha' '0.7' '--sar-lambda' '0.01'
if ($LASTEXITCODE -ne 0) {throw 'Failed: label-clusflot'}
& $Python -u run_cifar_bench.py '--scenario' 'feature-pair' '--method' 'heterofl' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output
if ($LASTEXITCODE -ne 0) {throw 'Failed: feature-pair-heterofl'}
& $Python -u run_cifar_bench.py '--scenario' 'label-static' '--method' 'heterofl' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output
if ($LASTEXITCODE -ne 0) {throw 'Failed: label-heterofl'}
& $Python -u run_cifar_bench.py '--scenario' 'feature-pair' '--method' 'fedrolex' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output
if ($LASTEXITCODE -ne 0) {throw 'Failed: feature-pair-fedrolex'}
& $Python -u run_cifar_bench.py '--scenario' 'label-static' '--method' 'fedrolex' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output
if ($LASTEXITCODE -ne 0) {throw 'Failed: label-fedrolex'}
& $Python -u run_cifar_bench.py '--scenario' 'feature-pair' '--method' 'mscfl' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output
if ($LASTEXITCODE -ne 0) {throw 'Failed: feature-pair-mscfl'}
& $Python -u run_cifar_bench.py '--scenario' 'label-static' '--method' 'mscfl' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output
if ($LASTEXITCODE -ne 0) {throw 'Failed: label-mscfl'}
& $Python -u run_cifar_bench.py '--scenario' 'feature-pair' '--method' 'subflot' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output '--sar-lambda' '0.01'
if ($LASTEXITCODE -ne 0) {throw 'Failed: feature-pair-subflot'}
& $Python -u run_cifar_bench.py '--scenario' 'label-static' '--method' 'subflot' '--beta' '0.3' '--device' 'cuda' '--seed' '42' '--rounds' '40' '--drift-after' '20' '--groupnorm' '--local-epochs' '3' '--mscfl-pre-epochs' '1' '--batch-size' '128' '--optimizer' 'sgd' '--lr' '0.01' '--archive' $Archive '--output' $Output '--sar-lambda' '0.01'
if ($LASTEXITCODE -ne 0) {throw 'Failed: label-subflot'}
