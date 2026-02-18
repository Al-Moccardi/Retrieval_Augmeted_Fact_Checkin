# NETWICE Backend Preflight Checks - Professional Edition
# Requires Windows PowerShell 5.0+
$ErrorActionPreference = "Continue"

# ==================== CONFIGURATION ====================
$StartTime = Get-Date
$PassedCount = 0
$FailedCount = 0

$Checks = @(
    @{ Name = "Unit Tests"; Command = 'python -m unittest discover -s backend/tests -v' },
    @{ Name = "Python Compilation"; Command = 'python -m compileall backend frontend' },
    @{ Name = "Code Style (ruff)"; Command = 'python -m ruff check backend/tests backend/core/auth.py backend/core/observability.py backend/core/api' },
    @{ Name = "Import Sorting (isort)"; Command = 'python -m isort --check-only backend/tests backend/core/auth.py backend/core/observability.py backend/core/api/schemas.py' },
    @{ Name = "Type Validation (mypy)"; Command = 'python -m mypy backend/core/auth.py backend/core/observability.py backend/core/api/schemas.py --ignore-missing-imports' }
)

# ==================== FUNCTIONS ====================

function Write-Header {
    Write-Host ""
    Write-Host "+-----------------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "|" -ForegroundColor Cyan -NoNewline
    Write-Host "                   NETWICE BACKEND PREFLIGHT CHECKS                      " -ForegroundColor White -NoNewline
    Write-Host "|" -ForegroundColor Cyan
    Write-Host "+-----------------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host ""
}

function Write-SystemInfo {
    Write-Host "|  SYSTEM INFORMATION" -ForegroundColor White
    Write-Host "|  " -ForegroundColor White -NoNewline
    Write-Host ("+--" + "-" * 61 + "+") -ForegroundColor Gray
    Write-Host ("|  | Machine    : {0,-40} |" -f $env:COMPUTERNAME) -ForegroundColor White
    Write-Host ("|  | Python     : {0,-40} |" -f (python --version 2>&1)) -ForegroundColor White
    Write-Host ("|  | Started    : {0,-40} |" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -ForegroundColor White
    Write-Host "|  " -ForegroundColor White -NoNewline
    Write-Host ("+--" + "-" * 61 + "+") -ForegroundColor Gray
    Write-Host ""
}

function Write-ProgressBar {
    param([int]$Current, [int]$Total)
    
    $Percent = [Math]::Round(($Current / $Total) * 100)
    $FilledBars = [Math]::Round($Percent / 5)
    $EmptyBars = 20 - $FilledBars
    $PercentStr = "{0:D3}" -f $Percent
    
    Write-Host "|  Progress: [" -ForegroundColor White -NoNewline
    Write-Host ("=" * $FilledBars) -ForegroundColor Green -NoNewline
    Write-Host ("-" * $EmptyBars) -ForegroundColor Gray -NoNewline
    Write-Host ("] $PercentStr%") -ForegroundColor White
}

function Write-CheckStart {
    param([int]$Num, [int]$Total, [string]$Name)
    Write-Host ("|  [{0}/{1}] {2,-48}" -f $Num, $Total, $Name) -ForegroundColor Cyan -NoNewline
}

function Write-CheckPass {
    Write-Host "PASS" -ForegroundColor Green
}

function Write-CheckFail {
    Write-Host "FAIL" -ForegroundColor Red
}

function Write-SeparatorLine {
    Write-Host "+-----------------------------------------------------------------------+" -ForegroundColor Cyan
}

function Write-DashLine {
    Write-Host "|" -ForegroundColor Cyan -NoNewline
    Write-Host ("-" * 71) -ForegroundColor Gray -NoNewline
    Write-Host "|" -ForegroundColor Cyan
}

function Show-SuccessSummary {
    param([int]$Passed, [int]$Total, [timespan]$Duration)
    
    Write-Host ""
    Write-SeparatorLine
    Write-Host "|" -ForegroundColor Green -NoNewline
    Write-Host ("  ALL CHECKS PASSED - READY FOR DEPLOYMENT".PadRight(71)) -ForegroundColor Green -NoNewline
    Write-Host "|" -ForegroundColor Green
    Write-SeparatorLine
    Write-Host ""
    Write-Host "|  RESULTS SUMMARY" -ForegroundColor Green
    Write-Host "|  " -ForegroundColor Green -NoNewline
    Write-Host ("+--" + "-" * 61 + "+") -ForegroundColor Gray
    Write-ProgressBar $Passed $Total
    Write-Host ("|  | Checks Passed : {0,-37}" -f "$Passed/$Total") -ForegroundColor Green -NoNewline
    Write-Host "|" -ForegroundColor Green
    
    $DurationStr = "{0:N2}s" -f $Duration.TotalSeconds
    Write-Host ("|  | Duration       : {0,-37}" -f $DurationStr) -ForegroundColor Green -NoNewline
    Write-Host "|" -ForegroundColor Green
    Write-Host ("|  | Status         : {0,-37}" -f "SUCCESS") -ForegroundColor Green -NoNewline
    Write-Host "|" -ForegroundColor Green
    Write-Host "|  " -ForegroundColor Green -NoNewline
    Write-Host ("+--" + "-" * 61 + "+") -ForegroundColor Gray
    Write-Host ""
    Write-SeparatorLine
    Write-Host ""
}

function Show-FailureSummary {
    param([int]$Passed, [int]$Total, [timespan]$Duration, [string]$FailedCheck)
    
    Write-Host ""
    Write-Host "+-----------------------------------------------------------------------+" -ForegroundColor Red
    Write-Host "|" -ForegroundColor Red -NoNewline
    Write-Host "  PREFLIGHT CHECK FAILED - DEPLOYMENT ABORTED".PadRight(71) -ForegroundColor Red -NoNewline
    Write-Host "|" -ForegroundColor Red
    Write-Host "+-----------------------------------------------------------------------+" -ForegroundColor Red
    Write-Host ""
    Write-Host "|  FAILURE DETAILS" -ForegroundColor Red
    Write-Host "|  " -ForegroundColor Red -NoNewline
    Write-Host ("+--" + "-" * 61 + "+") -ForegroundColor Gray
    Write-ProgressBar $Passed $Total
    Write-Host ("|  | Failed At     : {0,-37}" -f $FailedCheck) -ForegroundColor Red -NoNewline
    Write-Host "|" -ForegroundColor Red
    Write-Host ("|  | Checks Passed : {0,-37}" -f "$Passed/$Total") -ForegroundColor Red -NoNewline
    Write-Host "|" -ForegroundColor Red
    
    $DurationStr = "{0:N2}s" -f $Duration.TotalSeconds
    Write-Host ("|  | Duration       : {0,-37}" -f $DurationStr) -ForegroundColor Red -NoNewline
    Write-Host "|" -ForegroundColor Red
    Write-Host "|  " -ForegroundColor Red -NoNewline
    Write-Host ("+--" + "-" * 61 + "+") -ForegroundColor Gray
    Write-Host ""
    Write-Host "|  ACTION REQUIRED:" -ForegroundColor Red
    Write-Host "|    (1) Review the error output above" -ForegroundColor White
    Write-Host "|    (2) Fix the identified issues" -ForegroundColor White
    Write-Host "|    (3) Run this script again" -ForegroundColor White
    Write-Host ""
    Write-Host "+-----------------------------------------------------------------------+" -ForegroundColor Red
    Write-Host ""
}

# ==================== MAIN EXECUTION ====================

Clear-Host
Write-Header
Write-SystemInfo

Write-Host "|  EXECUTING CHECKS:" -ForegroundColor Yellow
Write-DashLine

$TotalChecks = $Checks.Count

for ($i = 0; $i -lt $TotalChecks; $i++) {
    $Check = $Checks[$i]
    $CheckNum = $i + 1
    
    Write-CheckStart $CheckNum $TotalChecks $Check.Name
    
    # Execute check
    Invoke-Expression $Check.Command 2>&1 | Out-Null
    $ExitCode = $LASTEXITCODE
    
    if ($ExitCode -eq 0) {
        Write-CheckPass
        $PassedCount++
    } else {
        Write-CheckFail
        $FailedCount++
        $ElapsedTime = (Get-Date) - $StartTime
        Show-FailureSummary $PassedCount $TotalChecks $ElapsedTime $Check.Name
        exit 1
    }
}

Write-DashLine

$ElapsedTime = (Get-Date) - $StartTime
Show-SuccessSummary $PassedCount $TotalChecks $ElapsedTime

exit 0
