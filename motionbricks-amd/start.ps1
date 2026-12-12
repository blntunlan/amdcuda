# MotionBricks on the RX 6650 XT (DirectML). Upstream code is untouched; mb_amd is patched in at runtime.
#   .\start.ps1                       -> Inbetweener
#   .\start.ps1 scene                 -> Scene Preview (SOMA gym)
#   .\start.ps1 scene -Fp16           -> Scene Preview, mixed FP16 model
#   .\start.ps1 check                 -> headless CPU vs GPU comparison
param(
    # Unitree G1 is not offered: its ONNX models are not downloaded (only SOMA).
    [ValidateSet('inbetweener', 'scene', 'primitive', 'editor', 'check')]
    [string]$App = 'inbetweener',
    [switch]$Fp16,
    [switch]$Cpu
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $env:USERPROFILE 'motionbricks-amd\.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "venv not found: $py" }
if ($Cpu) { $env:MB_PROVIDER = 'cpu' }
$env:PYTHONIOENCODING = 'utf-8'

$precision = @()
if ($Fp16) { $precision = @('--model-precision', 'fp16') }
switch ($App) {
    'inbetweener' { & $py "$here\run.py" app.inbetweener_demo @precision }
    'scene'       { & $py "$here\run.py" app.scene_preview --scene assets/scenes/soma_gym.scene.json @precision }
    'primitive'   { & $py "$here\run.py" app.smart_primitive_editor }
    'editor'      { & $py "$here\run.py" app.scene_editor }
    'check'       { & $py "$here\check_headless.py" --precision $(if ($Fp16) { 'fp16' } else { 'fp32' }) }
}
