# Installs the MOV.3D engine on Windows: the same Python engine as the Mac, from the same lock files.
# Usage: powershell -ExecutionPolicy Bypass -File windows\engine-setup.ps1 [-Cpu]
param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not [Environment]::Is64BitOperatingSystem) { throw 'MOV.3D needs 64-bit Windows.' }
$uv = Join-Path $root 'uv.exe'
if (-not (Test-Path $uv)) { $uv = (Get-Command uv -ErrorAction Stop).Source }

# The window shows the text after ERROR instead of the PowerShell trace.
trap { Write-Output "ERROR $($_.Exception.Message)"; exit 1 }
function Run { & $uv @args; if ($LASTEXITCODE) { throw "uv failed: $($args -join ' ')" } }

$env:SAM2_BUILD_CUDA = '0'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
function Engine { Run sync --locked --no-dev --python cpython-3.12-windows-x86_64-none }
function Vision {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $root '.venv-sam31'
    try { Run sync --locked --no-dev --project envs/sam31 --python cpython-3.13-windows-x86_64-none }
    finally { Remove-Item Env:UV_PROJECT_ENVIRONMENT }
}

# The CUDA 13 builds need a Turing card (7.5) and driver 580, or newer. Says what is missing; the window explains it.
function Missing {
    $rows = @()
    try { $rows = @(& nvidia-smi '--query-gpu=driver_version,compute_cap' '--format=csv,noheader') } catch { }
    $why = 'driver'                         # drivers too old to answer the question are too old for CUDA 13
    foreach ($row in $rows) {
        if ("$row" -notmatch '^\s*(\d+)[\d.]*\s*,\s*(\d+\.\d+)\s*$') { continue }
        $driver, $chip = [int]$Matches[1], [version]$Matches[2]
        if ($chip -lt [version]'7.5') { $why = 'card'; continue }
        if ($driver -ge 580) { return '' }
        return 'driver'
    }
    $why
}

# Each environment does a small sum on the device it will use.
function Check {
    & .venv\Scripts\python.exe -c "import torch, cv2, mediapipe, scipy, sam2; d = 'cuda' if torch.cuda.is_available() else 'cpu'; a = torch.ones(64, 64, device=d); assert (a @ a).sum().item() == 64**3; print('engine', torch.__version__, d)" | Out-Host
    if ($LASTEXITCODE) { return 'The engine did not start.' }
    & .venv-sam31\Scripts\python.exe -c "import mlx.core as mx, mlx_cv; a = mx.random.normal((64, 64)); mx.eval(a @ a); print('vision', mx.__version__, mx.default_device())" | Out-Host
    if ($LASTEXITCODE) { return 'The vision environment did not start.' }
    ''
}

Write-Output 'STEP 1 4 Engine'
Engine
Write-Output 'STEP 2 4 Vision'
Vision

# The CUDA builds are large, so they are only downloaded when there is an NVIDIA card able to use them.
$card = $false
if (-not $Cpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $why = Missing
    if ($why) { Write-Output "NOTE $why" } else {
        $card = $true
        Write-Output 'STEP 3 4 NVIDIA'
        Run pip install --python .venv\Scripts\python.exe --require-hashes --no-deps --index-strategy unsafe-best-match -r windows\cuda-engine.txt
        Run pip uninstall --python .venv-sam31\Scripts\python.exe mlx-cpu
        Run pip install --python .venv-sam31\Scripts\python.exe --require-hashes -r windows\cuda-vision.txt
    }
}
Write-Output 'STEP 4 4 Check'
$bad = Check
if ($bad -and $card) {                      # the card did not work after all: back to the processor builds
    Write-Output 'NOTE failed'
    Engine
    Vision
    $bad = Check
}
if ($bad) { throw $bad }
