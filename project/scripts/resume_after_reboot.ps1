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

# 2. studies, in order. Each: a process pattern (is it running?), its log, the line that marks it done,
#    and the command that (re)starts it. A study is only started when the one before it is done.
$Python = Join-Path (Split-Path $Uwinspect -Parent) "python.exe"
$Studies = @(
    @{ Name = "full study"; Match = "run_full_study\.ps1"; Log = $Log; Done = "^=== done";
       Cmd = "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_full_study.ps1 -SkipBaseRegimes -SkipPrepare -Epochs 40 -Uwinspect `"$Uwinspect`"" }
    # Long GPU studies are added here only after they are approved. The Phase 0 screening was put on hold
    # on 30 Nov 2026 (official split leaks); the grouped-split study G1/G2 was approved the same day.
    @{ Name = "g study"; Match = "run_g_study\.py"; Log = (Join-Path $LogDir "g_study.log"); Done = "^=== g study done";
       Cmd = "`"$Python`" scripts\run_g_study.py" }
    # SelfWaits: the script itself waits until the study before it has finished, so it may start together with it
    @{ Name = "ext study"; Match = "run_ext_study\.py"; Log = (Join-Path $LogDir "ext_study.log"); Done = "^=== ext study done";
       Cmd = "`"$Python`" scripts\run_ext_study.py"; SelfWaits = $true }
    @{ Name = "ext2 study"; Match = "run_ext2_study\.py"; Log = (Join-Path $LogDir "ext2_study.log"); Done = "^=== ext2 study done";
       Cmd = "`"$Python`" scripts\run_ext2_study.py"; SelfWaits = $true }
)
$PauseFlag = Join-Path $LogDir "PAUSE_TRAINING"    # present = do not (re)start any GPU training study
if (Test-Path $PauseFlag) { Note "training paused ($PauseFlag exists): no study restarted"; exit 0 }
$blocked = $false
foreach ($s in $Studies) {
    if ($blocked -and -not $s.SelfWaits) { exit 0 }
    $running = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match $s.Match }
    if ($running) { Note "$($s.Name) already running (PID $($running[0].ProcessId))"; $blocked = $true; continue }
    if ((Test-Path $s.Log) -and (Select-String -Path $s.Log -Pattern $s.Done -Quiet)) { Note "$($s.Name) finished"; continue }
    if (Test-Path $s.Log) {
        $stem = [IO.Path]::GetFileNameWithoutExtension($s.Log)
        Rename-Item $s.Log ($stem + "_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
    }
    Start-Detached "cmd.exe /c `"$($s.Cmd) > `"$($s.Log)`" 2>&1`""
    Note "$($s.Name) restarted"
    $blocked = $true
}
if ($blocked) { exit 0 }
Note "all studies finished; nothing to restart (the task stays installed to restart the dashboard)"
