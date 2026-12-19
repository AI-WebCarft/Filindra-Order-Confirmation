# Lit phrases.csv avec les voix françaises de Windows (hors ligne) et écrit un WAV par phrase et par voix.
#   powershell -ExecutionPolicy Bypass -File evaluation\stt_synthetique\voix_windows.ps1 -Sortie <dossier>
# Ce sont des voix de SYNTHÈSE : utiles pour comparer deux décodages sur le même son, pas pour prédire un vrai client.
param([Parameter(Mandatory)][string]$Sortie)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
[void][Windows.Storage.Streams.DataReader,Windows.Storage.Streams,ContentType=WindowsRuntime]
$as = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Op($op, $t) { $k = $as.MakeGenericMethod($t).Invoke($null, @($op)); $k.Wait(); $k.Result }
$y = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
[void](New-Item -ItemType Directory -Force $Sortie)
$Sortie = (Resolve-Path $Sortie).Path
$phrases = Import-Csv (Join-Path $PSScriptRoot 'phrases.csv') -Encoding UTF8
foreach ($v in [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.Language -eq 'fr-FR' }) {
  $y.Voice = $v
  foreach ($p in $phrases) {
    $st = Wait-Op ($y.SynthesizeTextToStreamAsync($p.texte)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $r = New-Object Windows.Storage.Streams.DataReader($st.GetInputStreamAt(0))
    [void](Wait-Op ($r.LoadAsync([uint32]$st.Size)) ([uint32]))
    $b = New-Object byte[] $st.Size; $r.ReadBytes($b)
    [IO.File]::WriteAllBytes((Join-Path $Sortie "$($v.DisplayName.Split(' ')[1])_$($p.id).wav"), $b)
  }
}
