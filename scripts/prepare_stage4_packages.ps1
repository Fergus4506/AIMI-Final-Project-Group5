[CmdletBinding()]
param(
    [switch]$Download,
    [switch]$Install
)

$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$expectedRoot = [IO.Path]::GetFullPath('D:\人工智慧醫學影像應用\project\final_project_repo')
if ($root -ne $expectedRoot) { throw "Unexpected repository root: $root" }
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Missing repo .venv Python 3.12' }

Set-Location -LiteralPath $root
Remove-Item Env:PYTHONHOME,Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:VIRTUAL_ENV = Join-Path $root '.venv'
$env:PATH = "$(Join-Path $root '.venv\Scripts');$env:PATH"
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PIP_REQUIRE_VIRTUALENV = '1'
$env:PIP_CONFIG_FILE = 'NUL'
$env:HF_HUB_OFFLINE = '1'
$cache = Join-Path $root 'artifacts\runtime'
foreach ($key in 'TEMP','TMP','PIP_CACHE_DIR','TORCH_HOME','HF_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','XDG_CACHE_HOME') {
    $dir = Join-Path $cache $key
    Set-Item "Env:$key" $dir
}

$wheelDir = Join-Path $root 'artifacts\wheels'
$expectedFiles = @(
    'torch-2.11.0+cu128-cp312-cp312-win_amd64.whl',
    'torchvision-0.26.0+cu128-cp312-cp312-win_amd64.whl',
    'timm-1.0.31-py3-none-any.whl',
    'pillow-13.0.0-cp312-cp312-win_amd64.whl',
    'numpy-2.3.5-cp312-cp312-win_amd64.whl'
)
$lock = Join-Path $root 'docs\aptos_linear_probe\requirements-stage4.txt'
$requirements = @(Get-Content -LiteralPath $lock)
if ($requirements.Count -ne 28 -or ($requirements | Where-Object { $_ -notmatch '^[A-Za-z0-9_.-]+==[A-Za-z0-9.+-]+$' })) {
    throw 'Unexpected Stage 4 package list'
}

& $python -I -B -c "import sys,pathlib as p; v=p.Path('.venv').resolve(); assert sys.version_info[:2]==(3,12) and v.parent==p.Path.cwd() and p.Path(sys.prefix).resolve()==v and sys.prefix!=sys.base_prefix and p.Path(sys.executable).resolve()==v/'Scripts'/'python.exe'; print(sys.version,sys.executable)"
if ($LASTEXITCODE) { throw 'Wrong Python environment' }
if ($Download -or $Install) {
    New-Item -ItemType Directory -Force -Path $wheelDir | Out-Null
    foreach ($key in 'TEMP','TMP','PIP_CACHE_DIR','TORCH_HOME','HF_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','XDG_CACHE_HOME') {
        New-Item -ItemType Directory -Force -Path (Join-Path $cache $key) | Out-Null
    }
}
if ($Download) {
    & $python -I -B -m pip --disable-pip-version-check download --only-binary=:all: --no-deps --index-url 'https://download.pytorch.org/whl/cu128' --dest $wheelDir 'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128'
    if ($LASTEXITCODE) { throw 'Official PyTorch cu128 wheel download failed' }

    $wheelArgs = @((Join-Path $wheelDir $expectedFiles[0]), (Join-Path $wheelDir $expectedFiles[1]))
    $wheelArgs += @($requirements | Where-Object { $_ -notmatch '^(torch|torchvision)==' })
    & $python -I -B -m pip --disable-pip-version-check download --only-binary=:all: --index-url 'https://pypi.org/simple' --dest $wheelDir @wheelArgs
    if ($LASTEXITCODE) { throw 'PyPI dependency wheel resolution failed' }
}

if ($Install) {
    foreach ($name in $expectedFiles) {
        if (!(Test-Path -LiteralPath (Join-Path $wheelDir $name) -PathType Leaf)) { throw "Required wheel missing: $name (run with -Download first)" }
    }
    & $python -I -B -m pip --disable-pip-version-check install --only-binary=:all: --dry-run --no-index --find-links $wheelDir @requirements
    if ($LASTEXITCODE) { throw 'Offline install dry-run failed; environment was not changed' }
    & $python -I -B -m pip --disable-pip-version-check install --only-binary=:all: --no-index --find-links $wheelDir @requirements
    if ($LASTEXITCODE) { throw 'Offline installation failed' }
}

& $python -I -B -m pip --disable-pip-version-check show torch torchvision timm Pillow numpy
if ($LASTEXITCODE) { throw 'Package version inspection failed' }
foreach ($name in $expectedFiles) {
    if (!(Test-Path -LiteralPath (Join-Path $wheelDir $name) -PathType Leaf)) { Write-Warning "Wheel missing: $name" }
}
& $python -I -B -m pip --disable-pip-version-check check
if ($LASTEXITCODE) { throw 'Dependency conflict: pip check failed' }
