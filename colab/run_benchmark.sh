#!/usr/bin/env bash
# Run the RTCoreCompute RT-peak benchmark on Google Colab (Linux).
# Target GPU: L4 (Ada, sm_89, RT cores) or any RTX/SM89 GPU.
# A100/H100 have no RT cores and will fail OptiX context creation.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== GPU / driver ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
nvcc --version | tail -1 || true

echo "=== build tools (apt if missing) ==="
if ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq cmake build-essential
fi

# NVML: CMake prefers /usr/lib64-nvidia/libnvidia-ml.so (Colab driver runtime).
# Fallback symlink for other distros whose driver lib is .so.1 in the multiarch dir.
if [ ! -e /usr/local/lib/libnvidia-ml.so ]; then
  for cand in /usr/lib64-nvidia/libnvidia-ml.so /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1; do
    if [ -e "$cand" ]; then
      ln -sf "$cand" /usr/local/lib/libnvidia-ml.so
      ldconfig || true
      echo "linked libnvidia-ml.so -> $cand"
      break
    fi
  done
fi

echo "=== build (rtpeak_demo + rtcc_test only; Vulkan/DXR apps are Windows-only) ==="
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rtpeak_demo rtcc_test -j"$(nproc)"

BIN_DIR=build
if [ -f build/Release/rtpeak_demo ]; then BIN_DIR=build/Release; fi
cd "$BIN_DIR"
mkdir -p results
echo "=== correctness test ==="
./rtcc_test | tail -1

echo "=== headline: OptiX trisat saturation (exact tri-test count) ==="
RTCC_SAT=2 ./rtpeak_demo trisat 262144 65536 1 3

echo "=== controls ==="
RTCC_SAT=2 ./rtpeak_demo trivial 0 65536 64 2
RTCC_SAT=2 ./rtpeak_demo rootmiss 0 65536 256 2

echo "=== exact-count box candidates (custom AABBs) ==="
./rtpeak_demo boxcount 64 4096 4 1
./rtpeak_demo boxsat 1024 65536 256 2

echo "=== optional: DMM + clusters (OptiX) ==="
./rtpeak_demo dmmsat 4096 65536 16 1 5 3 || true
./rtpeak_demo clusat 87040 65536 3 1 85 || true

echo "=== done. CSVs are in $BIN_DIR/results/ ==="
ls -la results/ || true