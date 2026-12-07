param(
    [ValidateSet('all','setup','prepare','metrics','video','report','package')][string]$Stage='all',
    [string]$BasePython='',
    [ValidateRange(1,24)][int]$BatchSize=16
)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:RAGAS_DO_NOT_TRACK='true'
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:HF_HUB_DISABLE_XET='1'
$env:LANGSMITH_TRACING='false'
$env:LANGCHAIN_TRACING_V2='false'
if (!$BasePython) {
    $candidate=Join-Path $env:USERPROFILE 'miniconda3/envs/MMIP_LLM/python.exe'
    $BasePython=if (Test-Path -LiteralPath $candidate) { $candidate } else { 'python' }
}
$venv=Join-Path $PSScriptRoot '.runtime/venv'
$python=Join-Path $venv 'Scripts/python.exe'
$installed=Join-Path $venv 'Lib/site-packages/ragas/__init__.py'

function Check-Exit([string]$Operation) {
    if ($LASTEXITCODE -ne 0) { throw "$Operation failed with exit code $LASTEXITCODE" }
}
function Run-Code([string]$File,[string[]]$Arguments=@()) {
    & $python -u (Join-Path $PSScriptRoot "Code/$File") @Arguments
    Check-Exit $File
}

if ($Stage -eq 'setup' -or !(Test-Path -LiteralPath $installed)) {
    if (!(Test-Path -LiteralPath $python)) {
        & $BasePython -m venv --system-site-packages $venv
        Check-Exit 'Create venv'
    }
    & $python -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
    Check-Exit 'Install evaluation packages'
}
if ($Stage -eq 'prepare' -or ($Stage -eq 'all' -and !(Test-Path -LiteralPath (Join-Path $PSScriptRoot 'Data/frozen_runs.json')))) {
    Run-Code 'prepare.py'
}
if ($Stage -in @('all','metrics')) { Run-Code 'evaluate.py' @('--batch-size',"$BatchSize") }
if ($Stage -in @('all','video')) {
    Run-Code 'measure_media.py'
    Run-Code 'video_audit.py'
}
if ($Stage -eq 'report') { Run-Code 'report.py' }
if ($Stage -in @('all','package')) { Run-Code 'report.py' @('--package') }
