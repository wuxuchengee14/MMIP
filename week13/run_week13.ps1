param([ValidateSet('all','verify','1','2','3')][string]$Stage='all',[string]$Python='')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
if (!$Python) {
    $Python=Join-Path $env:USERPROFILE 'miniconda3/envs/MMIP_LLM/python.exe'
    if (!(Test-Path -LiteralPath $Python)) { $Python='python' }
}
foreach ($n in 1..3) {
    if ($Stage -in @('all',"$n")) {
        & $Python -u (Join-Path $PSScriptRoot "homework$n/Code/run.py")
        if ($LASTEXITCODE -ne 0) {throw "Homework $n failed"}
    }
}
& $Python (Join-Path $PSScriptRoot 'report.py')
if ($LASTEXITCODE -ne 0) {throw 'Verification failed'}
Write-Output 'Week 13 verified. Reports regenerated.'
