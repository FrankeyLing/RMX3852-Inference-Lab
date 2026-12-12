@echo off
setlocal
where cl.exe >nul 2>&1
if errorlevel 1 (
    echo Run this test from an x64 Native Tools Command Prompt for Visual Studio.
    exit /b 1
)
pushd "%~dp0" || exit /b 1
set "OUT=%CD%\..\..\..\build\native\tests\attention"
if not exist "%OUT%\" mkdir "%OUT%"
if not exist "%OUT%\" goto fail
set "TMP=%OUT%"
set "TEMP=%OUT%"
cl.exe /nologo /O2 /EHsc /std:c++17 /utf-8 /I.. verify.cpp /Fo"%OUT%\verify.obj" /Fe"%OUT%\verify.exe"
if errorlevel 1 goto fail
set "CB_SPARSE_FUSE=0"
"%OUT%\verify.exe" || goto fail
set "CB_SPARSE_FUSE=1"
"%OUT%\verify.exe" || goto fail
popd
exit /b 0
:fail
popd
exit /b 1
