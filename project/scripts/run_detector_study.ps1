# Train and evaluate all four regimes of the enhancement-for-detection study, one after another.
# Usage (from project/):  powershell -File scripts\run_detector_study.ps1 [-Epochs 40] [-Seed 0]
#        powershell -File scripts\run_detector_study.ps1 -Uwinspect D:\FYP\.venv\Scripts\uwinspect.exe
param([int]$Epochs = 40, [int]$Seed = 0, [string]$Variant = "conservative", [string]$Model = "yolo11s-seg.pt",
      [string]$Uwinspect = "")
$ErrorActionPreference = "Continue"
$env:PYTHONWARNINGS = "ignore"
$uw = $Uwinspect
if (-not $uw) { $uw = Join-Path (Split-Path $PSScriptRoot -Parent) ".venv\Scripts\uwinspect.exe" }
if (-not (Test-Path $uw)) { $uw = (Get-Command uwinspect -ErrorAction SilentlyContinue).Source }
if (-not $uw) { throw "uwinspect not found: pass -Uwinspect <path to .venv\Scripts\uwinspect.exe>" }
foreach ($r in "R1_original", "R2_enhanced", "R3_mixed", "R4_control") {
    Write-Output "=== $r  ($(Get-Date -Format s))"
    & $uw detector train --regime $r --variant $Variant --model $Model --epochs $Epochs --batch 8 --seed $Seed 2>&1 |
        Select-String -Pattern "mask_map|box_map|Error|Traceback" | ForEach-Object { $_.Line }
}
Write-Output "=== summary ($(Get-Date -Format s))"
& $uw detector summary
