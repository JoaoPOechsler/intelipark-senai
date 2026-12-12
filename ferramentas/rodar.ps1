# Roda uma etapa do projeto com o Python do .venv e grava o log em logs\<etapa>.log
param([Parameter(Mandatory = $true)][string]$Etapa, [string]$Args1 = "")
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location (Split-Path $PSScriptRoot)
New-Item -ItemType Directory -Force logs | Out-Null
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"
$log = "logs\$Etapa.log"
$vpy = ".venv\Scripts\python.exe"
$mapa = @{
    "setup"     = @("powershell", "-ExecutionPolicy", "Bypass", "-File", "ferramentas\setup.ps1")
    "baixar"    = @($vpy, "-u", "baixar_video.py")
    "setores"   = @($vpy, "-u", "ferramentas\conferir_setores.py")
    "processar" = @($vpy, "-u", "processar_video.py", "--dia")
    "avaliar"   = @($vpy, "-u", "avaliar.py")
    "app"       = @($vpy, "-m", "streamlit", "run", "app.py", "--server.headless", "true", "--browser.gatherUsageStats", "false")
}
$cmd = $mapa[$Etapa]
if ($Etapa -eq "app") { Start-Job { Start-Sleep 5; Start-Process "http://localhost:8501" } | Out-Null }
$extra = @(); if ($Args1) { $extra = $Args1.Split(" ") }
function Log($l) { Write-Host $l; Add-Content -Path $log -Value $l -Encoding UTF8 }
Set-Content -Path $log -Value "=== $Etapa $(Get-Date -Format s) ===" -Encoding UTF8
& $cmd[0] @($cmd[1..($cmd.Count - 1)] + $extra) 2>&1 | ForEach-Object { Log "$_" }
Log "=== FIM $Etapa (codigo $LASTEXITCODE) $(Get-Date -Format s) ==="
