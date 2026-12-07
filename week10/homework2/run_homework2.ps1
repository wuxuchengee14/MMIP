param(
    [ValidateSet('all','record','index','evaluate','report','ui','package')][string]$Stage = 'all',
    [string]$Python = '',
    [string]$VoiceDir = '',
    [int]$Port = 5011
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_DISABLE_XET = '1'
if (!$Python) {
    $CondaPy = Join-Path $env:USERPROFILE 'miniconda3/envs/MMIP_LLM/python.exe'
    $Python = if (Test-Path -LiteralPath $CondaPy) { $CondaPy } else { 'python' }
}
function Run-Code([string]$File, [string[]]$Arguments = @()) {
    & $Python -u (Join-Path $PSScriptRoot "Code/$File") @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$File failed with exit code $LASTEXITCODE" }
}
if ($Stage -eq 'record' -or ($Stage -eq 'all' -and ($VoiceDir -or !(Test-Path -LiteralPath (Join-Path $PSScriptRoot 'Data/corpus.json'))))) {
    $recordArgs = @()
    if ($VoiceDir) { $recordArgs = @('--voice-dir', (Resolve-Path -LiteralPath $VoiceDir).Path) }
    Run-Code 'corpus.py' $recordArgs
}
if ($Stage -in @('all','index')) { Run-Code 'video_rag.py' @('index') }
if ($Stage -in @('all','evaluate')) { Run-Code 'evaluate.py' }
if ($Stage -in @('all','report')) { Run-Code 'report.py' }
if ($Stage -eq 'package') { Run-Code 'report.py' @('--package') }
if ($Stage -eq 'ui') { Run-Code 'app.py' @('--port', "$Port") }
