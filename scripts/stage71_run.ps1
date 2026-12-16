$env:DOTNET_CLI_TELEMETRY_OPTOUT=$env:POWERSHELL_TELEMETRY_OPTOUT=$env:VSCODE_CLI_DISABLE_TELEMETRY=$env:DO_NOT_TRACK='1'
$env:APPLICATIONINSIGHTS_CONFIGURATION_CONTENT='{"DisableTelemetry":true}'
$env:OTEL_SDK_DISABLED='true'
$env:HTTP_PROXY=$env:HTTPS_PROXY=$env:ALL_PROXY='http://127.0.0.1:1'
$env:NO_PROXY=''
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
Set-Location -LiteralPath $root
if ([IO.Path]::GetFullPath((git rev-parse --show-toplevel)) -ne $root) { throw 'Repo mismatch' }
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Missing repo .venv' }
Remove-Item Env:PYTHONHOME,Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:VIRTUAL_ENV = Join-Path $root '.venv'
$env:PATH = "$(Join-Path $root '.venv\Scripts');$env:PATH"
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PIP_REQUIRE_VIRTUALENV = '1'
$env:PIP_CONFIG_FILE = 'NUL'
$env:HF_HUB_OFFLINE = '1'
$cache = Join-Path $root 'artifacts\aptos_lp\stage7_1\runtime'
foreach ($key in 'TEMP','TMP','PIP_CACHE_DIR','TORCH_HOME','HF_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','XDG_CACHE_HOME') {
    $dir = Join-Path $cache $key
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Set-Item "Env:$key" $dir
}
& $python -I -B -c "import sys,pathlib as p; v=p.Path('.venv').resolve(); assert v.parent==p.Path.cwd() and p.Path(sys.prefix).resolve()==v and sys.prefix!=sys.base_prefix and p.Path(sys.executable).resolve()==v/'Scripts'/'python.exe'; print(sys.version,sys.executable)"
if ($LASTEXITCODE) { throw 'Wrong Python environment' }
$env:POWERSHELL_TELEMETRY_OPTOUT=$env:DOTNET_CLI_TELEMETRY_OPTOUT=$env:DO_NOT_TRACK=$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES = if ($env:STAGE7_GPU -eq '1') {'0'} else {'-1'}
$env:PIP_NO_INDEX=$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
& $python -I -B -u scripts/stage71_offline.py @args
if ($LASTEXITCODE) {throw "Stage 7.1 exit $LASTEXITCODE"}
