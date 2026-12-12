@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ferramentas\rodar.ps1" -Etapa processar
echo.
echo Pode fechar esta janela.
pause
