@echo off
setlocal
cd /d "%~dp0"
where cl >nul 2>nul
if errorlevel 1 (
    echo Uruchom x64 Native Tools Command Prompt z MSVC i Windows SDK.
    exit /b 1
)
cl /nologo /std:c++17 /EHsc /O2 /MT /utf-8 /openmp ^
    main.cpp graf.cpp algorytmy_cpu.cpp testy.cpp /Fe:program.exe
if errorlevel 1 exit /b 1
echo Gotowe. Uruchom: program.exe
