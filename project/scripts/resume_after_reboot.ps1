# Run at Windows logon by the scheduled task "SUBSEA FYP resume study" (see install below).
# After a power cut / reboot it:
#   1. starts the dashboard (http://localhost:8501) if it is not running;
#   2. restarts the experimental study if it is NOT finished and NOT already running.
# Finished training runs are skipped and an interrupted run resumes from its last epoch,
# so restarting never repeats finished work.
#
# Install (current user, no admin):  powershell -ExecutionPolicy Bypass -File scripts\resume_after_reboot.ps1 -Install
# Remove:                             powershell -ExecutionPolicy Bypass -File scripts\resume_after_reboot.ps1 -Uninstall
param([switch]$Install, [switch]$Uninstall,
      [string]$Uwinspect = "D:\FYP\.venv\Scripts\uwinspect.exe",
      [string]$LogDir = "D:\FYP\.cache")
$TaskName = "SUBSEA FYP resume study"
$Project = Split-Path $PSScriptRoot -Parent
$Log = Join-Path $LogDir "full_study.log"
$Events = Join-Path $LogDir "resume_after_reboot.log"
function Note($m) { "$(Get-Date -Format s)  $m" | Add-Content -Path $Events -Encoding utf8 }

if ($Install) {
    $action = New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    $trigger.Delay = "PT1M"   # wait 1 minute after logon so the GPU driver and disks are ready
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -Description "Restarts the SUBSEA FYP experiments and dashboard after a reboot (until the study is done)." -Force | Out-Null
    Write-Output "installed scheduled task '$TaskName'"
    exit 0
}
if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "removed scheduled task '$TaskName'"
    exit 0
}

# ---- runs at logon ----------------------------------------------------------------------
function Start-Detached($cmd) {   # through WMI, so the process does not belong to this task
    Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
        -Arguments @{ CommandLine = $cmd; CurrentDirectory = $Project } | Out-Null
}

# 1. dashboard
try { Invoke-WebRequest "http://localhost:8501" -UseBasicParsing -TimeoutSec 5 | Out-Null; Note "dashboard already up" }
catch {
    Start-Detached "cmd.exe /c `"`"$Uwinspect`" dashboard > `"$LogDir\dashboard.log`" 2>&1`""
    Note "dashboard started"
}

# 2. study
$running = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "run_full_study\.ps1" }
if ($running) { Note "study already running (PID $($running[0].ProcessId))"; exit 0 }
if ((Test-Path $Log) -and (Select-String -Path $Log -Pattern "^=== done" -Quiet)) {
    Note "study already finished; removing this task"
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    exit 0
}
if (Test-Path $Log) { Rename-Item $Log ("full_study_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log") }
Start-Detached ("cmd.exe /c `"powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_full_study.ps1 " +
                "-SkipBaseRegimes -SkipPrepare -Epochs 40 -Uwinspect `"$Uwinspect`" > `"$Log`" 2>&1`"")
Note "study restarted"
