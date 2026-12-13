param([string]$Source="enhanced/reports/FINAL_TECHNICAL_REPORT.docx",[string]$Target="enhanced/reports/FINAL_TECHNICAL_REPORT.pdf")
$ErrorActionPreference='Stop'
$inputFile=(Resolve-Path -LiteralPath $Source).Path
$outputFile=[System.IO.Path]::GetFullPath((Join-Path (Get-Location) $Target))
$application = New-Object -ComObject Word.Application
try {
    $application.Visible=$false
    $application.DisplayAlerts=0
    $file=$application.Documents.Open($inputFile,$false,$true,$false)
    try {
        $file.ExportAsFixedFormat($outputFile,17,$false,0,0,1,1,0,$true,$true,1)
        Write-Output $outputFile
    } finally { $file.Close(0) }
} finally { $application.Quit(0) }
