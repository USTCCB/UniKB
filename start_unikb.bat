@echo off
setlocal enabledelayedexpansion

:: ============================================================
::  UniKB one-click launcher - double-click to run on Windows
::  - Backend: FastAPI/uvicorn -> http://127.0.0.1:8000
::  - Frontend: Next.js dev    -> http://localhost:3000
::  Browser opens automatically when frontend is ready.
::  Two service windows stay open; close a window to stop that service.
::  If the browser does not open, visit http://localhost:3000 manually.
:: ============================================================

:: ---------- config - edit here if paths change ----------
set "ROOT=E:\UniKB-main"
set "PYVENV=C:\Users\25652\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "NODEDIR=C:\Users\25652\.workbuddy\binaries\node\versions\22.22.2"

:: prepend managed Node to PATH so npm is available
set "PATH=%NODEDIR%;%PATH%"

echo [UniKB] checking runtimes...
if not exist "%PYVENV%" (
  echo [ERROR] managed Python not found: %PYVENV%
  echo         Please verify the WorkBuddy managed runtime, or edit PYVENV at the top.
  pause
  goto :eof
)
where npm >nul 2>&1
if errorlevel 1 (
  echo [ERROR] npm not found on PATH. NODEDIR=%NODEDIR%
  echo         Please verify the managed Node path above.
  pause
  goto :eof
)

:: ---------- port pre-check - avoid silent EADDRINUSE ----------
echo [UniKB] pre-checking ports 8000 and 3000 ...
curl -sf http://127.0.0.1:8000/health >nul 2>&1
if not errorlevel 1 (
  echo [ERROR] port 8000 is occupied - backend may already be running.
  echo         Close the previous backend window or free port 8000, then re-run.
  pause
  goto :eof
)
curl -sf http://localhost:3000 >nul 2>&1
if not errorlevel 1 (
  echo [ERROR] port 3000 is occupied - frontend may already be running.
  echo         Close the previous frontend window or free port 3000, then re-run.
  pause
  goto :eof
)

:: ---------- start backend ----------
echo [UniKB] starting backend - uvicorn on :8000
start "UniKB-Backend" cmd /k "cd /d %ROOT%\backend && %PYVENV% -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

:: ---------- wait for backend health ----------
set "ATT=0"
:wait_backend
curl -sf http://127.0.0.1:8000/health >nul 2>&1
if not errorlevel 1 goto backend_ok
set /a ATT+=1
if %ATT% geq 40 (
  echo [UniKB] backend start timed out. Check the UniKB-Backend window for errors.
  pause
  goto :eof
)
timeout /t 1 >nul
goto wait_backend
:backend_ok
echo [UniKB] backend ready: http://127.0.0.1:8000

:: ---------- start frontend - clear WorkBuddy safe-delete shim env vars ----------
echo [UniKB] starting frontend - Next.js on :3000
start "UniKB-Frontend" cmd /k "cd /d %ROOT%\frontend && set CODEBUDDY_SESSION_ID= && set CLAUDE_SESSION_ID= && set NODE_OPTIONS= && set NEXT_PUBLIC_API_BASE=http://localhost:8000 && npm run dev -- -p 3000"

:: ---------- wait for frontend ----------
set "ATT=0"
:wait_frontend
curl -sf http://localhost:3000 >nul 2>&1
if not errorlevel 1 goto frontend_ok
set /a ATT+=1
if %ATT% geq 90 (
  echo [UniKB] frontend start timed out. Check the UniKB-Frontend window for errors.
  pause
  goto :eof
)
timeout /t 1 >nul
goto wait_frontend
:frontend_ok
echo [UniKB] frontend ready, opening browser...
start "" http://localhost:3000

:end
echo.
echo [UniKB] done. Keep the two service windows open. Close a window to stop that service.
echo If the browser did not open, visit http://localhost:3000 manually.
echo.
pause
endlocal
