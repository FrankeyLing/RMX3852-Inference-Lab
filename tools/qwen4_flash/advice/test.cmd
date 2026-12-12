@echo off
setlocal
cd /d "%~dp0" || exit /b 1
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VC=%%i"
if not defined VC exit /b 1
call "%VC%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist obj\ mkdir obj
if not exist obj\ exit /b 1
set "TEMP=%CD%\obj"
set "TMP=%TEMP%"
cl.exe /nologo /D_CRT_SECURE_NO_WARNINGS /W4 /WX /EHsc /std:c++17 /O2 /utf-8 test_regions.cpp /Foobj\test_regions.obj /Feobj\test_regions.exe
if errorlevel 1 exit /b 1
obj\test_regions.exe
exit /b %errorlevel%
