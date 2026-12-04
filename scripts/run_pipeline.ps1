# Resume / reproduce the Task 2 pipeline on a SHARED machine.
#
# Every finished (config, seed) run is cached under results/*/runs/, so re-running skips
# completed work. Shared-machine policy (see src/common/utils.py):
#   * a cheap pre-launch gate waits until available RAM and free commit cover the step's
#     measured footprint plus ~3 GB headroom for other jobs (per-step thresholds below);
#   * Python runs at below-normal priority; if memory is tight when a run is about to
#     start, or free commit drops below 2 GB mid-run, it EXITS with code 75 and releases
#     everything, and this script retries later. Our jobs yield; they never push others
#     into out-of-memory.
#
#   powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Only jena
#   powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Only verify
#   powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Only ablation
param([ValidateSet("all", "forda", "ablation", "verify", "jena")][string]$Only = "all")

# "Continue": TensorFlow/Keras log to stderr, which Windows PowerShell 5.1 would turn
# into terminating errors under "Stop" when redirected. Failures are caught via exit code.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:KERAS_BACKEND = "torch"
$env:PYTHONUNBUFFERED = "1"
$env:GUARD_EXIT = "1"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results\search\logs, results\forecast_search\logs, results\verification | Out-Null

function Wait-Resources([double]$MinRam, [double]$MinCommit) {
    $announced = $false
    while ($true) {
        $os = Get-CimInstance Win32_OperatingSystem
        $availGB = (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue / 1024
        $freeCommitGB = $os.FreeVirtualMemory / 1MB
        if ($availGB -ge $MinRam -and $freeCommitGB -ge $MinCommit) { return }
        if (-not $announced) {
            Write-Host ("[pipeline] waiting for memory: available {0:N1} GB, free commit {1:N1} GB" -f $availGB, $freeCommitGB)
            $announced = $true
        }
        Start-Sleep -Seconds 120
    }
}

function Invoke-Step([string]$Name, [string[]]$PyArgs, [string]$Log, [double]$MinRam = 2.5, [double]$MinCommit = 6) {
    Write-Host "[pipeline] $Name"
    $env:GUARD_MIN_RAM_GB = "$MinRam"
    $env:GUARD_MIN_COMMIT_GB = "$MinCommit"
    while ($true) {
        Wait-Resources $MinRam $MinCommit
        # cmd-level redirection keeps the log as the UTF-8 bytes Python writes
        # (PowerShell 5.1's *>> would re-encode it as UTF-16).
        cmd /c "`"$py`" $($PyArgs -join ' ') >> `"$Log`" 2>&1"
        if ($LASTEXITCODE -eq 75) {
            Write-Host "[pipeline] $Name yielded to other jobs (memory); retrying when memory frees"
            Start-Sleep -Seconds 300
            continue
        }
        if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE); see $Log" }
        return
    }
}

if ($Only -in "all", "forda") {
    $log = "results\search\logs\pipeline.log"
    Invoke-Step "FordA greedy search (rounds 1-3)" @("-m", "src.classification.search") "results\search\logs\search.log"
    Invoke-Step "FordA legitimacy controls" @("-m", "src.classification.controls", "--page", "--model") $log
    Invoke-Step "FordA 5-seed final test evaluation" @("-m", "src.classification.final") $log
    Invoke-Step "FordA figures + search log" @("-m", "src.classification.report") $log
}
if ($Only -in "all", "forda", "ablation") {
    $log = "results\search\logs\pipeline.log"
    Invoke-Step "FordA decision audit" @("-m", "src.classification.decisions") $log
    Invoke-Step "FordA leave-one-out ablation (pre-registered rule)" @("-m", "src.classification.ablation") $log
}
if ($Only -in "all", "verify") {
    $log = "results\search\logs\verify.log"
    Invoke-Step "Independent PyTorch reimplementation" @("-I", "scripts\reimpl_torch.py", "--seeds", "42", "43", "44") $log
    Invoke-Step "Independent FordA checks" @("-I", "scripts\verify_forda.py") $log 1 2
}
if ($Only -in "all", "jena") {
    if ((Test-Path "results\forecast_search\FROZEN") -and $Only -ne "jena") {
        Write-Host "[pipeline] Jena track frozen (results\forecast_search\FROZEN); skipping"
        Write-Host "[pipeline] done"
        exit 0
    }
    if (Test-Path "results\forecast_search\FROZEN") {
        Write-Host "[pipeline] Jena track frozen (results\forecast_search\FROZEN); delete that file to resume the search"
        exit 0
    }
    $log = "results\forecast_search\logs\pipeline.log"
    Invoke-Step "Jena greedy search (rounds 1-2)" @("-m", "src.forecasting.search") "results\forecast_search\logs\search.log" 3 8
    Invoke-Step "Jena final evaluation + figures" @("-m", "src.forecasting.report", "--final") $log 3 8
}
Write-Host "[pipeline] done"
