@echo off
rem Build gufo-desk as a GUI-subsystem app (no console window).
rem A plain `go build` defaults to console subsystem and pops a CLI window,
rem so this script always passes -H windowsgui.
setlocal
cd /d "%~dp0"
echo Building gufo-desk.exe (GUI subsystem)...
go build -ldflags "-H windowsgui" -o gufo-desk.exe .
if errorlevel 1 (
    echo.
    echo BUILD FAILED
    exit /b 1
)
echo Done: %~dp0gufo-desk.exe
endlocal
