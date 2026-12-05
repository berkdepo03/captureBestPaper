@echo off
chcp 65001 >nul
set "PATH=%LOCALAPPDATA%\Programs\nodejs;%PATH%"
cd /d "%~dp0"
echo [SinavMatik AI] Gelistirme sunucusu baslatiliyor...
echo   - Bilgisayar: http://localhost:5173
echo   - Mobil Canli Kamera (HTTPS): https://[PC-IP]:5443
call "%LOCALAPPDATA%\Programs\nodejs\npm.cmd" run dev
