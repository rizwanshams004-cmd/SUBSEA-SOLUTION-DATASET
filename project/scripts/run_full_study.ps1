# Complete experimental study, in the order used for the FYP report. Run from project/.
#   powershell -ExecutionPolicy Bypass -File scripts\run_full_study.ps1 -Uwinspect <path\to\uwinspect.exe>
# Total on a GTX 1660 SUPER: about 11-12 hours. Every step can be re-run on its own.
# Safe to re-run after an interruption: every step that already produced its result file is skipped,
# an interrupted training run resumes from its last epoch, an unfinished video is redone.
param([string]$Uwinspect = "", [int]$Epochs = 40, [switch]$SkipBaseRegimes, [switch]$SkipPrepare,
      [int]$VideoWidth = 640, [string]$DataRoot = "D:\FYP")
$ErrorActionPreference = "Continue"
$env:PYTHONWARNINGS = "ignore"
$uw = if ($Uwinspect) { $Uwinspect } else { (Get-Command uwinspect).Source }
$py = Join-Path (Split-Path $uw -Parent) "python.exe"
function Step($name) { Write-Output "=== $name  ($(Get-Date -Format s))" }
function Have($rel) { Test-Path (Join-Path $DataRoot $rel) }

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

if (Have "runs\detector\cross_eval.json") { Step "detector cross-evaluation: already done, skipped" }
else { Step "detector cross-evaluation + visual predictions"; & $uw detector report }

if (Have "workspace\stage_e\temporal_uve38k\summary.md") { Step "temporal study: already done, skipped" }
else {
    # 640 px: the resolution the full deep-model set was tested at; 960 px ended without an error
    # message while all models were loaded at once on the 6 GB card.
    Step "temporal study on real video (UVE-38K Part I, width $VideoWidth)"
    & $py scripts\run_temporal_study.py --frames 150 --width $VideoWidth
}

if (Have "workspace\stage_e\lsui_test400\selective_decisions.csv") { Step "LSUI with selective: already done, skipped" }
else { Step "Stage E on LSUI including the selective rule"; & $uw evaluate-paired lsui --n 400 }

if (-not (Have "data\uieb\reference-890")) { Step "UIEB: references not downloaded, skipped" }
elseif (Have "workspace\stage_e\uieb_test400\summary.md") { Step "UIEB: already done, skipped" }
else { Step "Stage E on UIEB (UnDIVE was trained on UIEB: its scores there are not fair)"; & $uw evaluate-paired uieb --n 400 }

Step "report + homepage numbers"
& $py scripts\build_report.py
& $py website\build.py
Step "done"
