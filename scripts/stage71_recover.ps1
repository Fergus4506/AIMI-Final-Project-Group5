param([switch]$CheckOnly)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
Set-Location -LiteralPath (Split-Path $PSScriptRoot)
$dir='artifacts/aptos_lp/stage7_1/run01'
$guard=[IO.File]::Open((Join-Path (Resolve-Path $dir) 'recover.lock'),'OpenOrCreate','ReadWrite','None')
try {
    if(Test-Path "$dir/recovery.done"){Write-Output 'Already completed.';return}
    if([IO.Path]::GetFullPath((git rev-parse --show-toplevel)) -ne (Get-Location).Path){throw 'Repo mismatch'}
    & .venv\Scripts\python.exe -I -B -c "import pathlib,sys; assert pathlib.Path(sys.prefix).resolve()==pathlib.Path('.venv').resolve(); print(sys.version.split()[0],sys.executable)"
    if($LASTEXITCODE){throw 'Check repo .venv'}
    nvidia-smi --query-gpu=name,memory.free --format=csv
    if($LASTEXITCODE){throw 'GPU unavailable'}
    $log="$dir/recovery.log"
    $deadline="$dir/recovery.deadline"
    if($CheckOnly -and !(Test-Path $deadline)){throw 'No recovery deadline found'}
    if(!(Test-Path $deadline)){[DateTimeOffset]::UtcNow.AddHours(12).ToString('o') | Set-Content $deadline}
    $env:STAGE71_DEADLINE=Get-Content $deadline
    $exe=(Get-Process -Id $PID).Path
    while([DateTimeOffset]::UtcNow -lt [DateTimeOffset]::Parse($env:STAGE71_DEADLINE)){
        foreach($name in 'monitor','queue'){
            $probe=[IO.File]::Open((Join-Path (Resolve-Path $dir) "$name.lock"),'OpenOrCreate','ReadWrite','None')
            $probe.Dispose()
        }
        $attempt=1
        if(Test-Path $log){$attempt+=@(Select-String -Path $log -Pattern ' start attempt=').Count}
        if($attempt -gt 4){throw 'Recovery attempts exhausted'}
        Write-Output "Next attempt $attempt/4. Local deadline $(([DateTimeOffset]::Parse($env:STAGE71_DEADLINE)).ToLocalTime())"
        if($CheckOnly){
            & ./scripts/stage71_monitor.ps1 -CheckOnly
            Write-Output 'Check only. No worker started.'
            return
        }
        "$(Get-Date -Format o) start attempt=$attempt supervisor=$PID" | Add-Content $log
        & $exe -NoProfile -NonInteractive -File scripts/stage71_monitor.ps1 2>> "$dir/recovery-$attempt.err" | Tee-Object -FilePath "$dir/recovery-$attempt.out" -Append
        $rc=$LASTEXITCODE
        "$(Get-Date -Format o) exit=$rc attempt=$attempt" | Add-Content $log
        if($rc -eq 0 -and @(Get-ChildItem "$dir/gpu/retry_*.json").Count -eq 725){
            Get-Date -Format o | Set-Content "$dir/recovery.done"
            return
        }
        if(@(Get-ChildItem "$dir/gpu/retry_*.json").Count -ge 725){throw 'Inspect postprocessing'}
        Start-Sleep -Seconds 45
    }
    throw 'Recovery deadline reached'
} finally {
    $guard.Dispose()
}
