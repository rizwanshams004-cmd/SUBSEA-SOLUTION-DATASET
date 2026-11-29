# Complete experimental study, in the order used for the FYP report. Run from project/.
#   powershell -ExecutionPolicy Bypass -File scripts\run_full_study.ps1 -Uwinspect <path\to\uwinspect.exe>
# Total on a GTX 1660 SUPER: about 11-12 hours. Every step can be re-run on its own.
# Safe to re-run after an interruption: finished training runs are skipped, an interrupted one restarts.
param([string]$Uwinspect = "", [int]$Epochs = 40, [switch]$SkipBaseRegimes, [switch]$SkipPrepare)
$ErrorActionPreference = "Continue"
$env:PYTHONWARNINGS = "ignore"
$uw = if ($Uwinspect) { $Uwinspect } else { (Get-Command uwinspect).Source }
$py = Join-Path (Split-Path $uw -Parent) "python.exe"
function Step($name) { Write-Output "=== $name  ($(Get-Date -Format s))" }

if (-not $SkipPrepare) {
    Step "data: original + conservative + selective + uvenet versions of LIACi"
    foreach ($v in "conservative", "selective", "uvenet") { & $uw detector prepare --variant $v }
}

if (-not $SkipBaseRegimes) {
    Step "detector R1-R4 (conservative enhancement)"
    powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_detector_study.ps1" -Epochs $Epochs -Uwinspect $uw
}
Step "detector R2 with UVE-Net, R2 with selective, R3 mixed with selective"
& $uw detector train --regime R2_enhanced --variant uvenet --epochs $Epochs --batch 8
& $uw detector train --regime R2_enhanced --variant selective --epochs $Epochs --batch 8
& $uw detector train --regime R3_mixed --variant selective --epochs $Epochs --batch 8

Step "detector cross-evaluation + visual predictions"
& $uw detector report

Step "temporal study on real video (UVE-38K Part I)"
& $py scripts\run_temporal_study.py --frames 150 --width 960

Step "Stage E on LSUI including the selective rule"
& $uw evaluate-paired lsui --n 400
Step "done"
