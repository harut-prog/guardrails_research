$ErrorActionPreference = 'Stop'
$root = 'C:\Users\arutg\Desktop\МИФИ\НИР Осень'
$qa = Join-Path $root 'report\qa\презентация'
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class ResearchFonts {
    [DllImport("gdi32.dll", CharSet=CharSet.Unicode)]
    public static extern int AddFontResourceEx(string file, uint flags, IntPtr reserved);
}
"@
foreach ($font in @('Montserrat-Regular.ttf', 'Montserrat-Bold.ttf')) {
    $path = Join-Path $root ('report\assets\fonts\' + $font)
    [ResearchFonts]::AddFontResourceEx($path, 0, [IntPtr]::Zero) | Out-Null
}
$source = Get-ChildItem -LiteralPath (Join-Path $qa 'exports') -Filter '*.pptx' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$target = Join-Path $root 'report\НИР_текущий_доклад.pptx'
if (-not (Test-Path -LiteralPath $target)) { Copy-Item -LiteralPath $source.FullName -Destination $target -Force }
$app = New-Object -ComObject PowerPoint.Application
try {
    $deck = $app.Presentations.Open($target, -1, 0, 0)
    try {
        $pdf = Join-Path $root 'report\НИР_текущий_доклад.pdf'
        $deck.SaveAs($pdf, 32)
        $render = Join-Path $qa 'rendered'
        New-Item -ItemType Directory -Path $render -Force | Out-Null
        $deck.Export($render, 'PNG', 1600, 900)
        Write-Output ('Slides: ' + $deck.Slides.Count)
        Write-Output ('PDF: ' + $pdf)
        Write-Output ('Rendered: ' + $render)
    }
    finally { $deck.Close() }
}
finally { $app.Quit() }