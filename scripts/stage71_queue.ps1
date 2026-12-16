param([ValidateSet("formal","retry")] [string]$Phase = "formal",[switch]$CheckOnly)
$ErrorActionPreference="Stop"
$env:STAGE7_GPU="1"
$root="artifacts/aptos_lp/stage7_1/run01"
$folder="$root/gpu"
$queueLock=[IO.File]::Open((Join-Path (Resolve-Path $root) 'queue.lock'),'OpenOrCreate','ReadWrite','None')
try {
$time=Get-Date
$cal=@(Get-ChildItem $folder -Filter 'calibrate_M6_17_1_*.json' | ForEach-Object {Get-Content $_.FullName -Raw|ConvertFrom-Json})
if($cal.Count -ne 12){throw 'Calibration not complete'}
$seconds=0
foreach($row in $cal){
    $groups=if($row.batch -le 8){19}else{9}
    $seconds+=$groups * 5 * (230 * ($row.times |Measure-Object -Average).Average/1000 + 3)
}
$seconds+=95*16
if($seconds -ge 43200){throw 'Over 12 hours'}
if(!$CheckOnly){"Projected seconds $seconds" | Set-Content "$root/estimate.log" -Encoding ASCII}
$jobs=foreach($round in 0..4){
    foreach($seed in 17,42,2026){
        $models=if($seed -eq 17){@(0,1,2,3,4,5,6,7,8)}else{@(0,4,6,7,8)}
        for($k=0;$k -lt $models.Count;$k++){
            $m=$models[($k+2*$round)%$models.Count]
            [pscustomobject]@{model=$m;seed=$seed;round=$round}
        }
    }
}
if(!$CheckOnly -and !(Test-Path "$root/$Phase-order.csv")){
    $jobs | Export-Csv "$root/$Phase-order.csv" -NoTypeInformation
}
if($Phase -eq 'retry'){
    # Windows PowerShell 5.1 pipes a JSON array as one object. Enumerate it explicitly.
    $keys=Get-Content "$folder/retry.json" -Raw | ConvertFrom-Json
}
$total=0
$missing=0
foreach($job in $jobs){
    if($env:STAGE71_DEADLINE -and [DateTimeOffset]::UtcNow -ge [DateTimeOffset]::Parse($env:STAGE71_DEADLINE)){throw 'Recovery deadline reached'}
    $n=if($job.seed -eq 17){12}else{6}
    $pattern="${Phase}_M$($job.model)_$($job.seed)_$($job.round)_*.json"
    if($Phase -eq 'retry'){
        $n=@($keys | Where-Object {$_ -like "$($job.seed)_*"}).Count
    }
    $found=@(Get-ChildItem $folder -Filter $pattern).Count
    $total+=$n
    if($found -gt $n){throw "Unexpected files for $pattern ($found/$n)"}
    if($found -eq $n){continue}
    if($CheckOnly){
        if(!$missing){Write-Output "First pending: $pattern ($found/$n)"}
        $missing+=$n-$found
        continue
    }
    if(((Get-Date)-$time).TotalHours -ge 12){throw '12 h stop'}
    $stamp=Get-Date -Format o
    "$stamp $Phase $job" | Add-Content "$root/queue.log" -Encoding UTF8
    nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,memory.free,utilization.gpu --format=csv,noheader | Add-Content "$root/device.log"
    & ./scripts/stage71_run.ps1 gpu $Phase $job.model $job.seed $job.round 8 | ForEach-Object {
        Add-Content "$root/$Phase.log" $_ -Encoding UTF8
        Write-Output $_
    }
    if(@(Get-ChildItem $folder -Filter $pattern).Count -ne $n){throw "Missing $pattern"}
}
if($CheckOnly){
    if($Phase -eq 'retry' -and $total -ne 725){throw "Invalid queue size: $total"}
    Write-Output "Queue: $total measurements, $missing pending"
}
} finally {
    $queueLock.Dispose()
}
