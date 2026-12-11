#!/usr/bin/env bash
# Builds the patched llama.cpp on Linux.
#   ./scripts/linux/build.sh cuda   [llama.cpp dir]   # needs the CUDA toolkit (nvcc)
#   ./scripts/linux/build.sh vulkan [llama.cpp dir]   # needs libvulkan-dev + glslc (or the Vulkan SDK)
#   ./scripts/linux/build.sh cuda-vulkan
# Env: CUDA_ARCH (default "75;86;89"), JOBS (default nproc-1)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BACKEND="${1:-cuda}"
LLAMA="${2:-$ROOT/llama.cpp}"
JOBS="${JOBS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}"
OPTS=(-DCMAKE_BUILD_TYPE=Release -DGGML_RPC=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF)
case "$BACKEND" in
  cuda)        OPTS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-75;86;89}") ;;
  vulkan)      OPTS+=(-DGGML_VULKAN=ON) ;;
  cuda-vulkan) OPTS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-75;86;89}" -DGGML_VULKAN=ON) ;;
  *) echo "backend: cuda | vulkan | cuda-vulkan"; exit 1 ;;
esac
BUILD="$LLAMA/build-$BACKEND"
cmake -S "$LLAMA" -B "$BUILD" "${OPTS[@]}"
nice -n 10 cmake --build "$BUILD" -j "$JOBS" --target llama-server llama-bench llama-cli test-speculative-adaptive
"$BUILD/bin/test-speculative-adaptive"
"$BUILD/bin/llama-server" --version
echo "Done: $BUILD/bin"
