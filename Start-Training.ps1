param(
    [switch]$Worker,
    [switch]$Watch,
    [int]$WatchedProcessId,
    [string]$RunId
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDirectory = Join-Path $ProjectRoot 'logs'
$PowerShellExe = (Get-Process -Id $PID).Path

function Show-CompletionNotice([string]$Message) {
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [System.Windows.Forms.MessageBox]::Show(
            $Message,
            'Sepsis model training',
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Information
        ) | Out-Null
    } catch {
        # The log and status file remain available if Windows blocks UI notices.
    }
}

if (-not $Worker -and -not $Watch) {
    $RunId = Get-Date -Format 'yyyyMMdd_HHmmss'
    New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
    $log = Join-Path $LogDirectory "training_$RunId.log"
    $status = Join-Path $LogDirectory "training_$RunId.status.txt"
    Set-Content -LiteralPath $status -Value "RUNNING`nStarted: $(Get-Date -Format o)`nLog: $log"

    $workerArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$($MyInvocation.MyCommand.Path)`" -Worker -RunId $RunId"
    $process = Start-Process -FilePath $PowerShellExe `
        -ArgumentList $workerArgs -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru
    Write-Host "Training started in the background (PID $($process.Id))."
    Write-Host "It uses local files and does not require an internet connection."
    Write-Host "Log: $log"
    Write-Host "Status: $status"
    exit 0
}

if ($Watch -and -not $Worker) {
    New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
    $status = Join-Path $LogDirectory "training_$RunId.status.txt"
    Set-Content -LiteralPath $status -Value "RUNNING`nWatching existing training process ID $WatchedProcessId`nStarted: $(Get-Date -Format o)"
    $workerArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$($MyInvocation.MyCommand.Path)`" -Worker -Watch -WatchedProcessId $WatchedProcessId -RunId $RunId"
    $process = Start-Process -FilePath $PowerShellExe `
        -ArgumentList $workerArgs -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru
    Write-Host "Completion watcher started (PID $($process.Id)) for process $WatchedProcessId."
    exit 0
}

try {
    New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
    $log = Join-Path $LogDirectory "training_$RunId.log"
    $status = Join-Path $LogDirectory "training_$RunId.status.txt"
    if ($Watch) {
        Wait-Process -Id $WatchedProcessId -ErrorAction SilentlyContinue
        if ((Test-Path (Join-Path $ProjectRoot 'artifacts\sepsis_model.joblib')) -and
            (Test-Path (Join-Path $ProjectRoot 'artifacts\metrics.json'))) {
            $message = "Training completed successfully.`n`nModel and metrics are saved in artifacts\.`nLog: logs\training_$RunId.log"
            Set-Content -LiteralPath $status -Value "COMPLETED`nFinished: $(Get-Date -Format o)`n$message"
        } else {
            $message = "Training process ended without both expected output files. Check logs\training_$RunId.log and the training console."
            Set-Content -LiteralPath $status -Value "FAILED`nFinished: $(Get-Date -Format o)`n$message"
        }
        Show-CompletionNotice $message
        exit 0
    }

    $venvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $venvPython) {
        $python = $venvPython
    } else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pythonCommand) { throw 'Python was not found. Install Python and requirements before starting offline training.' }
        $python = $pythonCommand.Source
    }

    "Training started: $(Get-Date -Format o)`nPython: $python`nData: $(Join-Path $ProjectRoot 'archive')`n" |
        Set-Content -LiteralPath $log
    & $python (Join-Path $ProjectRoot 'src\train.py') `
        --data-dir (Join-Path $ProjectRoot 'archive') `
        --output-dir (Join-Path $ProjectRoot 'artifacts') *>> $log
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) { throw "Training exited with code $exitCode. See the log for details." }

    $message = "Training completed successfully.`n`nModel: artifacts\sepsis_model.joblib`nMetrics: artifacts\metrics.json`nLog: logs\training_$RunId.log"
    Set-Content -LiteralPath $status -Value "COMPLETED`nFinished: $(Get-Date -Format o)`n$message"
    Show-CompletionNotice $message
} catch {
    $failure = "Training failed: $($_.Exception.Message)`nLog: logs\training_$RunId.log"
    Add-Content -LiteralPath $log -Value "`n$failure`n$($_.ScriptStackTrace)"
    Set-Content -LiteralPath $status -Value "FAILED`nFinished: $(Get-Date -Format o)`n$failure"
    Show-CompletionNotice $failure
    exit 1
}
