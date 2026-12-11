# Builds the patched llama.cpp on Windows (Visual Studio 2022 + CMake).
#
#   .\scripts\windows\build.ps1 -Backend cuda          # NVIDIA only (CUDA Toolkit 12.x/13.x)
#   .\scripts\windows\build.ps1 -Backend vulkan        # any GPU with Vulkan (Vulkan SDK)
#   .\scripts\windows\build.ps1 -Backend cuda-vulkan   # NVIDIA by CUDA + AMD/Intel by Vulkan in ONE process
#   .\scripts\windows\build.ps1 -Backend cuda -CudaArch "75;86"   # e.g. GTX 16xx/RTX 20xx (75) + RTX 30xx (86)
#
# The binaries end up in bin-<backend> next to this repository, with the CUDA runtime DLLs copied in.
param(
    [ValidateSet('cuda', 'vulkan', 'cuda-vulkan')][string]$Backend = 'cuda',
    [string]$LlamaDir = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'llama.cpp'),
    [string]$CudaArch = '75;86;89',
    [int]$Jobs = [Math]::Max(1, [Environment]::ProcessorCount - 2),
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (-not $Out) { $Out = Join-Path $repoRoot "bin-$Backend" }
$build = Join-Path $LlamaDir "build-$Backend"
# Visual Studio does not recompile CUDA objects when only the architecture list changes:
# a build directory made for other architectures is wiped (otherwise e.g. a GTX 16xx fails with
# "no kernel image is available for execution on the device").
$stamp = Join-Path $build 'qwen4-accel-cuda-arch.txt'
if ($Backend -like 'cuda*' -and (Test-Path $build) -and ((Get-Content $stamp -ErrorAction SilentlyContinue) -ne $CudaArch)) {
    Write-Host "CUDA architectures changed: wiping $build" -ForegroundColor Yellow
    Remove-Item -Recurse -Force $build
}

$cfg = @('-S', $LlamaDir, '-B', $build, '-G', 'Visual Studio 17 2022', '-A', 'x64',
         '-DGGML_RPC=ON', '-DLLAMA_BUILD_TESTS=ON', '-DLLAMA_BUILD_EXAMPLES=OFF')
$cuda = $null
if ($Backend -like 'cuda*') {
    $cuda = $env:CUDA_PATH
    $c = @(Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory -ErrorAction SilentlyContinue |
           Where-Object { $_.Name -match '^v1[2-9]' } | Sort-Object { [version]($_.Name.TrimStart('v')) })
    if ($c.Count -gt 0) { $cuda = $c[-1].FullName }
    if (-not $cuda -or -not (Test-Path (Join-Path $cuda 'bin\nvcc.exe'))) { throw 'CUDA Toolkit 12/13 not found (nvcc.exe)' }
    $env:CUDA_PATH = $cuda
    $env:PATH = "$cuda\bin;$cuda\bin\x64;$env:PATH"
    Write-Host "CUDA Toolkit: $cuda (architectures $CudaArch)" -ForegroundColor Cyan
    $cfg += @('-DGGML_CUDA=ON', "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch", "-DCUDAToolkit_ROOT=$cuda", '-T', "cuda=$cuda")
}
if ($Backend -like '*vulkan') {
    if (-not $env:VULKAN_SDK) { throw 'VULKAN_SDK is not set: install the LunarG Vulkan SDK' }
    $cfg += '-DGGML_VULKAN=ON'
}

Write-Host "cmake $($cfg -join ' ')" -ForegroundColor DarkGray
& cmake @cfg; if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
if ($Backend -like 'cuda*') { Set-Content $stamp $CudaArch }
$targets = 'llama-server', 'llama-bench', 'llama-cli', 'test-speculative-adaptive'
& cmake --build $build --config Release -j $Jobs --target @targets; if ($LASTEXITCODE -ne 0) { throw 'build failed' }

New-Item -ItemType Directory -Force $Out | Out-Null
Get-ChildItem (Join-Path $build 'bin\Release') -File | Where-Object Extension -in '.exe', '.dll' | Copy-Item -Destination $Out -Force
if ($cuda) {
    foreach ($d in "$cuda\bin", "$cuda\bin\x64") {
        if (Test-Path $d) { Get-ChildItem $d -Filter '*.dll' | Where-Object Name -match '^(cudart64|cublas64|cublasLt64)_' | Copy-Item -Destination $Out -Force }
    }
}
& (Join-Path $Out 'test-speculative-adaptive.exe'); if ($LASTEXITCODE -ne 0) { throw 'test-speculative-adaptive failed' }
& (Join-Path $Out 'llama-server.exe') --version
Write-Host "Done: $Out" -ForegroundColor Green
