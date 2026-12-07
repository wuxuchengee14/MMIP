param(
    [ValidateSet('all','evaluate','report','package','ask')][string]$Stage='all',
    [string]$Python='',
    [ValidateRange(1,16)][int]$BatchSize=8,
    [string]$Question='',
    [ValidateSet('dense','graph_1hop','graph_2hop')][string]$Method='graph_1hop'
)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:HF_HUB_DISABLE_XET='1'
if (!$Python) {
    $environmentPython=Join-Path $env:USERPROFILE 'miniconda3/envs/MMIP_LLM/python.exe'
    $Python=if (Test-Path -LiteralPath $environmentPython) { $environmentPython } else { 'python' }
}
function Run-Code([string]$File,[string[]]$Arguments=@()) {
    & $Python -u (Join-Path $PSScriptRoot "Code/$File") @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$File failed with exit code $LASTEXITCODE" }
}
if ($Stage -in @('all','evaluate')) { Run-Code 'evaluate.py' @('--batch-size',"$BatchSize") }
if ($Stage -eq 'report') { Run-Code 'report.py' }
if ($Stage -in @('all','package')) { Run-Code 'report.py' @('--package') }
if ($Stage -eq 'ask') {
    if (!$Question.Trim()) { throw '-Stage ask requires -Question' }
    Run-Code 'evaluate.py' @('--method',$Method,'--question',$Question)
}
