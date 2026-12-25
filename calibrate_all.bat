@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Запуск полной калибровки всех каналов (7TV/BTTV эмоуты + VOD чаты + вебкамера/IRL)...
".venv\Scripts\python.exe" main.py --train --no-test-clip
echo.
pause
