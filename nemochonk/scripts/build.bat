@echo off
rem Builds the NemoChonk engine (target ncx) and its unit test. Usage: build.bat SOURCES BUILD [ARCHS]
rem Needs Visual Studio 2022 with C++, CMake 3.24+, Ninja and a CUDA toolkit (12.9 was used). Run it from an "x64 Native Tools" prompt.
rem ARCHS: 75 = GTX 16xx / RTX 20xx, 86 = RTX 30xx, 89 = RTX 40xx. Default: "75;86".
setlocal
if "%~2"=="" (echo Usage: build.bat SOURCES BUILD [ARCHS] & exit /b 1)
if "%CUDA_PATH%"=="" (echo CUDA_PATH is not set & exit /b 1)
set "ARCHS=%~3"
if "%ARCHS%"=="" set "ARCHS=75;86"
cmake -S "%~1\engine\src\nemochonk" -B "%~2" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%\bin\nvcc.exe" "-DCUDAToolkit_ROOT=%CUDA_PATH%" "-DCMAKE_CUDA_ARCHITECTURES=%ARCHS%" || exit /b 2
cmake --build "%~2" --target ncx nc_unit_test -j 4 || exit /b 3
echo BUILD OK
