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
Write-Output 'STEP 1 4 Engine'
Run sync --locked --no-dev --python cpython-3.12-windows-x86_64-none
Write-Output 'STEP 2 4 Vision'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $root '.venv-sam31'
Run sync --locked --no-dev --project envs/sam31 --python cpython-3.13-windows-x86_64-none
Remove-Item Env:UV_PROJECT_ENVIRONMENT

# The CUDA builds are large, so they are only downloaded when there is an NVIDIA card to use them.
$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidia -and -not $Cpu) {
    Write-Output 'STEP 3 4 NVIDIA'
    Run pip install --python .venv\Scripts\python.exe --require-hashes --no-deps --index-strategy unsafe-best-match -r windows\cuda-engine.txt
    Run pip uninstall --python .venv-sam31\Scripts\python.exe mlx-cpu
    Run pip install --python .venv-sam31\Scripts\python.exe --require-hashes -r windows\cuda-vision.txt
}
Write-Output 'STEP 4 4 Check'
& .venv\Scripts\python.exe -c "import torch, cv2, mediapipe, scipy, sam2; print('engine', torch.__version__, 'cuda' if torch.cuda.is_available() else 'cpu')"
if ($LASTEXITCODE) { throw 'The engine did not start.' }
& .venv-sam31\Scripts\python.exe -c "import mlx.core as mx, mlx_cv; a = mx.random.normal((64, 64)); mx.eval(a @ a); print('vision', mx.__version__, mx.default_device())"
if ($LASTEXITCODE) { throw 'The vision environment did not start.' }
