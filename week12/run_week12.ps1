param(
    [ValidateSet('setup','all','homework1','homework2','homework3','ui','verify','report','package')][string]$Stage='all',
    [string]$BasePython='',
    [int]$Port=5012
)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:HF_HUB_DISABLE_XET='1'
if (!$BasePython) {
    $condaPython=Join-Path $env:USERPROFILE 'miniconda3/envs/MMIP_LLM/python.exe'
    $BasePython=if (Test-Path -LiteralPath $condaPython) { $condaPython } else { 'python' }
}
$venv=Join-Path $PSScriptRoot '.runtime/venv'
$python=Join-Path $venv 'Scripts/python.exe'
function Check-Exit([string]$Label) {
    if ($LASTEXITCODE -ne 0) { throw "$Label failed with code $LASTEXITCODE" }
}
function Run-File([string]$Relative,[string[]]$Extra=@()) {
    & $python -u (Join-Path $PSScriptRoot $Relative) @Extra
    Check-Exit $Relative
}
if (!(Test-Path -LiteralPath $python)) {
    & $BasePython -m venv --system-site-packages $venv
    Check-Exit 'Virtual environment creation'
}
if ($Stage -eq 'setup' -or !(Test-Path -LiteralPath (Join-Path $venv 'Lib/site-packages/smolagents/__init__.py'))) {
    & $python -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
    Check-Exit 'Dependencies'
}
if ($Stage -in @('all','homework1')) { Run-File 'homework1/Code/run.py' }
if ($Stage -in @('all','homework2')) { Run-File 'homework2/Code/run.py' }
if ($Stage -in @('all','homework3')) { Run-File 'homework3/Code/run.py' }
if ($Stage -in @('all','report')) { Run-File 'reports.py' }
if ($Stage -eq 'ui') { Run-File 'app.py' @('--port',"$Port") }
if ($Stage -eq 'verify') { Run-File 'verify_browser.py' @('--port',"$Port") }
if ($Stage -eq 'package') { Run-File 'reports.py' @('--package') }
