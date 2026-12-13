param([int]$Threads = 4)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $project
$python = Join-Path $project '.venv\Scripts\python.exe'
$status = Join-Path $project 'PROGRESS.md'
$resumeCommand = '.\.venv\Scripts\python.exe -B run_optimizer_campaign.py --no-download --resume'

function Set-CampaignState([string]$state) {
    @(
        '# Optimizer campaign status'
        ''
        $state
        ''
        ('Last update: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'))
        ''
        ('Resume: ' + $resumeCommand)
        'Full logs: results/optimizer_campaign_stdout.log and results/optimizer_campaign_stderr.log'
        'Completed runs and candidate traces: results/optimizer_campaign/'
    ) | Set-Content -LiteralPath $status -Encoding utf8
}

try {
    if (-not (Test-Path -LiteralPath 'results/optimizer_smoke/profiling.json')) {
        throw 'Run and pass all-method smoke profiling before starting the campaign.'
    }
    Set-CampaignState 'Running the registered training and final evaluation campaign.'
    & $python -B run_optimizer_campaign.py --no-download --resume --threads $Threads
    if ($LASTEXITCODE -ne 0) { throw "Campaign exited with code $LASTEXITCODE" }
    Set-CampaignState 'Main campaign complete. Verifying and updating the standalone clone.'
    & $python -B -m scripts.finalize_optimizer_campaign
    if ($LASTEXITCODE -ne 0) { throw "Clone verification exited with code $LASTEXITCODE" }
    Set-CampaignState 'Campaign, report and standalone clone verified.'
}
catch {
    Set-CampaignState ('Stopped: ' + $_.Exception.Message)
    throw
}
