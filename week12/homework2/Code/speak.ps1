param([string]$InputPath,[string]$OutputPath)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$engine=[System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $voice=$engine.GetInstalledVoices() | Where-Object {$_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-TW'} | Select-Object -First 1
    if (!$voice) { throw 'Install a zh-TW Windows speech voice' }
    $engine.SelectVoice($voice.VoiceInfo.Name)
    $engine.SetOutputToWaveFile($OutputPath)
    $engine.Speak([IO.File]::ReadAllText($InputPath,[Text.Encoding]::UTF8))
    $engine.SetOutputToNull()
} finally { $engine.Dispose() }
