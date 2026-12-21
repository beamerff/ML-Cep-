@echo off
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 (
 echo Start Docker Desktop in Linux containers mode, wait for it to be ready and try again.
 pause
 exit /b 1
)
docker image inspect pulse-ecg:1.0 >nul 2>&1
if errorlevel 1 (
 docker compose build
 if errorlevel 1 goto failed
)
docker compose up --no-build --wait
if errorlevel 1 goto failed
for /f "tokens=*" %%P in ('docker compose port dashboard 8501') do (
 echo Dashboard ready at http://%%P
 start "" "http://%%P"
)
exit /b 0
:failed
docker compose logs --tail 30
echo Check the error above. If port 8518 is busy see README.txt.
pause
exit /b 1
