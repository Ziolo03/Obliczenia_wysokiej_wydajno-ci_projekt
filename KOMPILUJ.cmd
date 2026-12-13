@echo off
setlocal
cd /d "%~dp0"

where nvcc >nul 2>nul
if errorlevel 1 (
    echo Brak nvcc w PATH. Uruchom terminal z CUDA Toolkit.
    exit /b 1
)

where cl >nul 2>nul
if errorlevel 1 (
    echo Brak kompilatora C++. Uzyj x64 Native Tools Command Prompt.
    exit /b 1
)

rem Jeden program konsolowy. sm_89 to architektura RTX 4070.
rem Ta sama kompilacja obsluguje ogolny i dostrojony wariant GPU.
nvcc -std=c++17 -O3 -arch=sm_89 -cudart static ^
    -Xcompiler /EHsc -Xcompiler /O2 -Xcompiler /MT -Xcompiler /utf-8 -Xcompiler /openmp ^
    main.cpp pomiary.cpp graf.cpp algorytmy_cpu.cpp algorytmy_gpu.cu testy.cpp ^
    -o program.exe

if errorlevel 1 exit /b 1
echo Gotowe. Uruchom: program.exe
