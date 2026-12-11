$ErrorActionPreference='Stop'
$work=Join-Path $env:USERPROFILE 'clusflot-day4-final-cifar'
$python=Join-Path $env:USERPROFILE 'ClusFLOT-Day1/.venv-gpu/Scripts/python.exe'
$worker=Join-Path $work 'clusflot_day4_final_worker.py'
$command='"'+$python+'" -u "'+$worker+'"'
$result=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$command;CurrentDirectory=$work}
$result | Select-Object ReturnValue,ProcessId | ConvertTo-Json -Compress
if ($result.ReturnValue -ne 0) {throw 'CIM worker start failed'}
