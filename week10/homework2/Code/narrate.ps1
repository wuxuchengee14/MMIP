param([Parameter(Mandatory=$true)][string]$Directory)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$engine = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice = $engine.GetInstalledVoices() | Where-Object {$_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-TW'} | Select-Object -First 1
    if (!$voice) { throw 'A zh-TW Windows System.Speech voice is required. You may also provide your own WAV files.' }
    $engine.SelectVoice($voice.VoiceInfo.Name)
    $engine.Rate = 0
    $entries = Get-Content -LiteralPath (Join-Path $Directory 'narration.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($entry in $entries.PSObject.Properties) {
        $engine.SetOutputToWaveFile((Join-Path $Directory ($entry.Name + '.wav')))
        $engine.Speak([string]$entry.Value)
        $engine.SetOutputToNull()
    }
} finally {
    $engine.Dispose()
}
