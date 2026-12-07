param(
    [ValidateSet('app','data','experiment','report','package')]
    [string]$Stage = 'app',
    [string]$Python = 'python',
    [int]$Port = 5010
)
$ErrorActionPreference = 'Stop'
$entry = @{
    app = 'app.py'; data = 'dataset.py'; experiment = 'experiment.py'
    report = 'report.py'; package = 'report.py'
}
$extra = @()
if ($Stage -eq 'app') { $extra = @('--port', "$Port") }
if ($Stage -eq 'package') { $extra = @('--package') }
$script = Join-Path $PSScriptRoot ('Code/' + $entry[$Stage])
& $Python -u -B -X utf8 $script @extra
if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
