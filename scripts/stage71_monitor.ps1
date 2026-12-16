param([switch]$CheckOnly)
$ErrorActionPreference='Stop'
$root='artifacts/aptos_lp/stage7_1/run01'
$env:POWERSHELL_TELEMETRY_OPTOUT=$env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
$env:STAGE7_GPU='0'
$env:VSCODE_CLI_DISABLE_TELEMETRY=$env:VSCMD_SKIP_SENDTELEMETRY=$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:VSTEST_TELEMETRY_OPTEDIN=$env:VS_TELEMETRY_OPTIN='0'
$env:APPLICATIONINSIGHTS_CONFIGURATION_CONTENT='{"DisableTelemetry":true}'
$env:OTEL_SDK_DISABLED='true'
$env:HTTP_PROXY=$env:HTTPS_PROXY=$env:ALL_PROXY='http://127.0.0.1:1'
$env:NO_PROXY=''

$folder="$root/gpu"
$lock=[IO.File]::Open((Join-Path (Resolve-Path $root) 'monitor.lock'),'OpenOrCreate','ReadWrite','None')
try {
    $keys=Get-Content "$folder/retry.json" -Raw|ConvertFrom-Json
    $expected=foreach($job in Import-Csv "$root/retry-order.csv"){
        foreach($key in $keys){
            $s,$batch,$route=$key.Split('_')
            if($s -eq $job.seed){"retry_M$($job.model)_${s}_$($job.round)_${batch}_$route"}
        }
    }
    $hash=(Get-FileHash scripts/stage71_gpu.py).Hash
    $checked=@{}
    function Confirm-StageMeasurement {
        param($File)
        $v=Get-Content $File.FullName -Raw | ConvertFrom-Json
        $name="retry_$($v.model)_$($v.seed)_$($v.round)_$($v.batch)_$($v.route)"
        if($File.BaseName -ne $name -or $name -notin $expected -or $v.code -ne $hash -or $v.warm -ne 30 -or $v.times.Count -ne 200 -or ($v.times|Measure-Object -Minimum).Minimum -le 0){throw "Invalid $name"}
        $checked[$name]=$File.Length
    }
    if($expected.Count -ne 725){throw 'Invalid retry matrix'}
    foreach($file in Get-ChildItem "$folder/retry_*.json"){Confirm-StageMeasurement $file}
    Write-Output "Verified $($checked.Count)/725. Remaining: $(725-$checked.Count)"
    & ./scripts/stage71_queue.ps1 retry -CheckOnly
    if($CheckOnly){return}
    $tag=Get-Date -Format 'yyyyMMdd-HHmmss'
    $stderr="$root/worker-$tag.err"
    $started=Get-Date
    if($env:HTTP_PROXY -ne 'http://127.0.0.1:1' -or $env:VSCMD_SKIP_SENDTELEMETRY -ne '1'){throw 'Offline settings missing'}
    $worker=Start-Process -WindowStyle Hidden -FilePath (Get-Process -Id $PID).Path -ArgumentList '-NoProfile','-NonInteractive','-File','scripts/stage71_queue.ps1','retry' -WorkingDirectory (Get-Location).Path -RedirectStandardOutput "$root/worker-$tag.log" -RedirectStandardError $stderr -PassThru
    # Keep a process handle so Windows PowerShell can read the exit code.
    $null=$worker.Handle
    $last=$started
    do {
        $worker.Refresh()
        $exited=$worker.HasExited
        $before=$checked.Count
        foreach($file in Get-ChildItem "$folder/retry_*.json"){
            if(!$checked.ContainsKey($file.BaseName)){Confirm-StageMeasurement $file}
        }
        if($checked.Count -gt $before){$last=Get-Date}
        $age=[int]((Get-Date)-$last).TotalSeconds
        $gpu=nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.free --format=csv,noheader,nounits
        $errorBytes=(Get-Item $stderr).Length
        $status=if($exited){"exit=$($worker.ExitCode)"}elseif($age -gt 360 -or $errorBytes -gt 0){'inspect'}else{'active'}
        $line="$(Get-Date -Format o) pid=$($worker.Id) $status verified=$($checked.Count)/725 idle_s=$age stderr_bytes=$errorBytes gpu_temp_util_free=$gpu"
        Add-Content "$root/heartbeat.log" $line -Encoding UTF8
        Write-Output $line
        if($exited){break}
        Start-Sleep -Seconds 30
    }while($true)
    if($worker.ExitCode -ne 0 -or $checked.Count -ne 725){throw "Queue incomplete, inspect $stderr"}
    foreach($step in 'summary','decisions','verify','qa'){
        if($step -eq 'verify'){& ./scripts/stage71_run.ps1 verify --recheck}
        else{& ./scripts/stage71_run.ps1 $step}
    }
} finally {
    $lock.Dispose()
}
