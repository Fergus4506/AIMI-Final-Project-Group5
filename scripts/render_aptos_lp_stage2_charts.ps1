param(
    [string]$FullMetrics = 'artifacts/aptos_lp/stage2_full/metrics.json',
    [string]$LowMetrics = 'artifacts/aptos_lp/stage2_low/metrics.json',
    [string]$OutputDirectory = 'reports/aptos_linear_probe'
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$full = Get-Content -LiteralPath $FullMetrics -Raw | ConvertFrom-Json -AsHashtable
$low = Get-Content -LiteralPath $LowMetrics -Raw | ConvertFrom-Json -AsHashtable
$test = $full.results.test
$validation = $full.results.validation.linear
$methods = @(
    @{ Key = 'linear'; Label = '線性分類頭'; Color = '#186B8B' }
    @{ Key = 'knn'; Label = '同預算 5-NN'; Color = '#B85C2B' }
    @{ Key = 'majority'; Label = '多數類別'; Color = '#81939D' }
)
$ink = '#142C39'
$muted = '#4A6370'
$blue = $methods[0].Color
$grid = '#DBE5E9'
$directory = New-Item -ItemType Directory -Path $OutputDirectory -Force

function Box($x, $y, $width, $height, $color) {
    $brush = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($color))
    try { $graphics.FillRectangle($brush, [float]$x, [float]$y, [float]$width, [float]$height) }
    finally { $brush.Dispose() }
}

function Line($x, $y, $endX, $endY, $color = $grid, $width = 1) {
    $pen = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml($color), [float]$width)
    try { $graphics.DrawLine($pen, [float]$x, [float]$y, [float]$endX, [float]$endY) }
    finally { $pen.Dispose() }
}

function Label($x, $y, $value, $size = 11, $color = $ink, $alignment = 'Near') {
    $font = [System.Drawing.Font]::new('Microsoft JhengHei', [float]$size, 'Regular', 'Pixel')
    $brush = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($color))
    $format = [System.Drawing.StringFormat]::new()
    try {
        $format.Alignment = $alignment
        $graphics.DrawString([string]$value, $font, $brush, [float]$x, [float]$y, $format)
    } finally {
        $format.Dispose()
        $brush.Dispose()
        $font.Dispose()
    }
}

function Dot($x, $y, $radius, $color) {
    $brush = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($color))
    try {
        $graphics.FillEllipse($brush, [float]($x-$radius), [float]($y-$radius),
            [float](2*$radius), [float](2*$radius))
    } finally { $brush.Dispose() }
}

function Save-Chart($number, $left, $top, $width, $height, [scriptblock]$draw) {
    $bitmap = [System.Drawing.Bitmap]::new((3*$width), (3*$height))
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    try {
        $graphics.Clear([System.Drawing.Color]::White)
        $graphics.SmoothingMode = 'AntiAlias'
        $graphics.TextRenderingHint = 'AntiAliasGridFit'
        $graphics.ScaleTransform(3, 3)
        $graphics.TranslateTransform(-$left, -$top)
        & $draw
        $path = Join-Path $directory.FullName "APTOS_Stage2_Charts-$number.png"
        $bitmap.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
        Write-Output $path
    } finally {
        $graphics.Dispose()
        $bitmap.Dispose()
    }
}

$nTrain = (Get-Content -LiteralPath (Join-Path (Split-Path -Parent $FullMetrics) 'locked_config.json') -Raw |
    ConvertFrom-Json -AsHashtable).knn_reference_count
$nTest = ($test.linear.support | Measure-Object -Sum).Sum
$nValidation = ($validation.support | Measure-Object -Sum).Sum

Save-Chart 1 30 110 715 155 {
    Label 39 119 '基準模型比較' 17
    foreach ($tick in 0,25,50,75,100) {
        $x = 163 + $tick*4.5
        Line $x 154 $x 245
        Label $x 247 "$tick%" 9 $muted Center
    }
    for ($i=0; $i -lt $methods.Count; $i++) {
        $method = $methods[$i]
        $row = $test[$method.Key]
        $y = 166+29*$i
        Label 39 $y $method.Label
        Box 163 $y (450*$row.macro_f1) 9 $method.Color
        Box 163 ($y+12) (450*$row.accuracy) 9 '#D6E2E7'
        Label (169+450*$row.macro_f1) ($y-2) ('{0:P2}' -f $row.macro_f1) 9
        Label (169+450*$row.accuracy) ($y+10) ('{0:P2}' -f $row.accuracy) 9
    }
    Label 640 165 '上列 Macro-F1' 10 $muted
    Label 640 184 '下列 Accuracy' 10 $muted
}

Save-Chart 2 30 308 715 275 {
    Label 39 317 '各級 Recall' 17
    for ($j=0; $j -lt 2; $j++) {
        $x=525+110*$j
        Box $x 324 9 9 $methods[$j].Color
        Label ($x+14) 320 $methods[$j].Label 10 $muted
    }
    foreach ($tick in 0,25,50,75,100) {
        $y=552-1.8*$tick
        Line 76 $y 732 $y
        Label 69 ($y-6) "$tick%" 9 $muted Far
    }
    for ($grade=0; $grade -lt 5; $grade++) {
        $x=137+130*$grade
        for ($j=0; $j -lt 2; $j++) {
            $v=$test[$methods[$j].Key].recall[$grade]
            $barX=$x-41+43*$j
            $y=552-180*$v
            Box $barX $y 36 (180*$v) $methods[$j].Color
            Label ($barX+18) ($y-14) ('{0:P2}' -f $v) 9 $ink Center
        }
        Label ($x-1) 559 "DR $grade  (n=$($test.linear.support[$grade]))" 10 $muted Center
    }
}

$points = foreach ($budget in 5,10,20,40,100) {
    if ($budget -eq 100) {
        @{ Budget=$budget; N=$nTrain; Mean=$validation.macro_f1; Sd=0; Values=@() }
        continue
    }
    $runs = @($low.results.GetEnumerator() | Where-Object {
        $_.Key.EndsWith(('_{0:00}pct.csv' -f $budget))
    } | Sort-Object Key | ForEach-Object Value)
    if ($runs.Count -ne 3) { throw "Expected 3 runs for budget $budget%" }
    $values = @($runs | ForEach-Object { $_.best.macro_f1 })
    $average = ($values | Measure-Object -Average).Average
    $squares = ($values | ForEach-Object { [Math]::Pow($_-$average,2) } | Measure-Object -Sum).Sum
    @{ Budget=$budget; N=$runs[0].count; Mean=$average
       Sd=[Math]::Sqrt($squares/($values.Count-1)); Values=$values }
}
$curveValues = @($points | ForEach-Object { $_.Mean-$_.Sd; $_.Mean+$_.Sd; $_.Values })
$bounds = $curveValues | Measure-Object -Minimum -Maximum
$yMin = [Math]::Min(40,5*[Math]::Floor(20*$bounds.Minimum))
$yMax = [Math]::Max(70,5*[Math]::Ceiling(20*$bounds.Maximum))

function Curve-Y($value) { 419-198*(100*$value-$yMin)/($yMax-$yMin) }

Save-Chart 3 30 111 291 329 {
    Label 39 122 '線性分類頭混淆矩陣' 17
    Label 39 151 "APTOS 內測，$nTest 張" 11 $muted
    Label 204 172 '預測等級' 10 $muted Center
    Label 39 197 '真實等級' 10 $muted
    for ($g=0; $g -lt 5; $g++) {
        Label (119+42*$g) 193 $g 10 $muted Center
        Label 88 (232+42*$g) $g 10 $muted Far
        for ($j=0; $j -lt 5; $j++) {
            $n=$test.linear.confusion_matrix[$g][$j]
            $ratio=$n/$test.linear.support[$g]
            $color='#{0:X2}{1:X2}{2:X2}' -f [int](240-211*$ratio),[int](247-145*$ratio),[int](250-110*$ratio)
            Box (98+42*$j) (219+42*$g) 40 40 $color
            $labelColor=if ($ratio -gt 0.68) { '#FFFFFF' } else { $ink }
            Label (118+42*$j) (231+42*$g) $n 12 $labelColor Center
        }
    }
}

Save-Chart 4 368 110 385 378 {
    Label 378 122 '標註預算與驗證表現' 17
    Label 378 151 "APTOS 驗證，$nValidation 張 · Macro-F1 (%)" 11 $muted
    $tickStep = if ($yMax-$yMin -gt 45) { 10 } else { 5 }
    for ($tick=$yMin; $tick -le $yMax; $tick+=$tickStep) {
        $y=Curve-Y ($tick/100)
        Line 421 $y 739 $y
        Label 414 ($y-6) $tick 9 $muted Far
    }
    $previous=$null
    for ($i=0; $i -lt $points.Count; $i++) {
        $point=$points[$i]
        $x=444+66*$i
        $v=$point.Mean
        $sd=$point.Sd
        $values=$point.Values
        if ($values.Count -gt 0) {
            $top=Curve-Y ($v+$sd)
            $bottom=Curve-Y ($v-$sd)
            Line $x $top $x $bottom $blue
            Line ($x-5) $top ($x+5) $top $blue
            Line ($x-5) $bottom ($x+5) $bottom $blue
            for ($j=0; $j -lt $values.Count; $j++) {
                Dot ($x-8+8*$j) (Curve-Y $values[$j]) 2 '#81939D'
            }
        }
        $y=Curve-Y $v
        if ($null -ne $previous) { Line $previous.X $previous.Y $x $y $blue 1.7 }
        Dot $x $y 4 $blue
        Label $x ((Curve-Y ($v+$sd))-18) ('{0:P2}' -f $v) 9 $ink Center
        Label $x 429 "$($point.Budget)%" 10 $ink Center
        Label $x 447 ('n={0:N0}' -f $point.N) 9 $muted Center
        $previous=@{ X=$x; Y=$y }
    }
    Label 379 468 '灰點：各種子　藍點：平均　誤差棒：±1 SD（少標註組）' 10 $muted
}
