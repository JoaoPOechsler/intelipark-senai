# Instala o ambiente do projeto: Python (se faltar), venv, PyTorch (CUDA se houver NVIDIA, senão CPU) e dependências.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot)
New-Item -ItemType Directory -Force logs | Out-Null

function Testar($exe, $args1) {
    try {
        $v = & $exe @args1 --version 2>&1
        if ($LASTEXITCODE -eq 0 -and "$v" -match "Python 3\.(\d+)") {
            $m = [int]$Matches[1]
            if ($m -ge 10 -and $m -le 13) { return $true }
        }
    } catch {}
    return $false
}

$py = $null; $pyArgs = @()
foreach ($c in @(@("py", "-3.12"), @("py", "-3.11"), @("py", "-3.13"), @("py", "-3.10"), @("python"))) {
    $a = @(); if ($c.Count -gt 1) { $a = $c[1..($c.Count - 1)] }
    if (Testar $c[0] $a) { $py = $c[0]; $pyArgs = $a; break }
}
if (-not $py) {
    Write-Host "Python 3.10-3.13 nao encontrado. Instalando Python 3.12 com winget..."
    winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
    $cand = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    if (Test-Path $cand) { $py = $cand } else { Write-Host "ERRO: instale o Python 3.12 manualmente."; exit 1 }
}
Write-Host "Python escolhido: $py $pyArgs"
& $py @pyArgs --version

if (-not (Test-Path ".venv\Scripts\python.exe")) { & $py @pyArgs -m venv .venv }
$vpy = ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
# Placa NVIDIA? PyTorch com CUDA (~2,5 GB). Senão (ex.: notebook AMD/Intel), versão só CPU (~200 MB).
$temNvidia = $false
try { nvidia-smi *> $null; if ($LASTEXITCODE -eq 0) { $temNvidia = $true } } catch {}
if ($temNvidia) { $idx = "https://download.pytorch.org/whl/cu126"; Write-Host "Placa NVIDIA encontrada: PyTorch com CUDA" }
else { $idx = "https://download.pytorch.org/whl/cpu"; Write-Host "Sem placa NVIDIA: PyTorch so CPU" }
& $vpy -m pip install torch torchvision --index-url $idx
& $vpy -m pip install -r requirements.txt
& $vpy -c "import torch, ultralytics, cv2, streamlit; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''); print('ultralytics', ultralytics.__version__, '| opencv', cv2.__version__, '| streamlit', streamlit.__version__)"
Write-Host "SETUP_CONCLUIDO"
