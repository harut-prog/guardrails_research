$ErrorActionPreference = 'Stop'
$source = Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.docx' | Where-Object { $_.Name.StartsWith([string][char]0x041A) } | Select-Object -First 1
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $document = $word.Documents.Open($source.FullName)
    $document.Repaginate()
    foreach ($toc in $document.TablesOfContents) { $toc.Update() }
    $document.Repaginate()
    $document.Save()
    Write-Output ('Pages: ' + $document.ComputeStatistics(2))
    $document.Close(0)
} finally { $word.Quit() }
