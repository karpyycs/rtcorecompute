# RTCoreCompute

RTCoreCompute is an OptiX engine built from scratch for experiments that run
ray traversal and ray intersection on NVIDIA RT cores. The target hardware is
the RTX 4060 on Windows and the NVIDIA L4 on Google Colab. The author read the
earlier rt-compute experiment as a reference and copied no code from it. This
project does not modify rt-compute or llama.cpp-quark.

## What runs where

| Work | Hardware |
|---|---|
| BVH traversal, ray and AABB tests, ray and triangle intersection | RT cores |
| Ray generation, miss and closest hit programs. These load a ray and write triangle id, instance id, t and barycentric coordinates to a results buffer | GPU streaming multiprocessors |
| Scene setup, launch submission, result retrieval, checking | CPU |

No CUDA kernel and no Tensor Core computes a result. The hit or miss answer,
the triangle id, the instance id, t and the barycentric coordinates come from
the hardware triangle intersection path. The shader programs only move those
values into memory.

## Code layout

```
include/rtcorecompute/   public API. Context, scene, pipeline, batch, buffer, types
include/rtccquery/       spatial query and ray sorting headers
src/                     engine implementation and CUDA kernels
device/                  OptiX device programs, with the saturation ray generators
apps/                    benchmark and experiment programs
benchmarks/bench.cpp     general benchmark modes
tests/correctness_test.cpp
scripts/                 Windows build, test and benchmark scripts
colab/                   Colab runner script and notebook
results/                 measured CSV files
third_party/optix/       OptiX 9.0 headers from NVIDIA, unmodified
third_party/vulkan/      Vulkan headers
```

The public classes are RTContext, RTScene, RTPipeline, RayEngine, RTBuffer
and PinnedBuffer. RTScene builds a geometry acceleration structure from
triangles and an instance acceleration structure on top of it. RTPipeline
builds one OptiX module, one pipeline and one shader binding table, and the
pipeline is reused for every launch. RayEngine sends one optixLaunch per
batch and returns control to the CPU without waiting.

## Build on Windows

Requirements are Visual Studio 2022 with MSVC 19.44, CMake 3.24 or newer, and
the CUDA 13.5 toolkit at the default install path. The toolkit path can be
overridden with `-DCUDAToolkit_ROOT=...`. nvcc compiles the device programs to
PTX for compute capability 8.9. A CMake rule rewrites the PTX version to 8.8
because the driver bundled OptiX 9.0.2 JIT accepts that version on this
machine. RESEARCH_NOTES.md records the details.

```
scripts\build.bat
scripts\test.bat
scripts\benchmark.bat
build\Release\rtcc_bench.exe rays
```

scripts\test.bat runs the correctness suite. The suite has 18 checks and
prints PASS when all 18 pass. scripts\benchmark.bat writes CSV files into
results.

## Build and run on Colab

COLAB.md has the full instructions. The short version is:

```
git clone https://github.com/karpyycs/rtcorecompute.git
bash colab/run_benchmark.sh
```

The tested Colab setup is an NVIDIA L4 with driver 580.82.07 and CUDA 13.0.
The build targets compute capability 8.9, so the GPU must be an L4 or another
RT core GPU with that compute capability. A100 and H100 cards have no RT
cores and OptiX context creation fails on them. The Vulkan and DXR benchmark
programs build on Windows only. The Colab script builds rtpeak_demo and
rtcc_test only.

## Measured RT core throughput

NVIDIA rates the RTX 4060 at 35 TFLOPS for RT work. That number is
24 streaming multiprocessors times 592 operations per SM per clock times
2460 MHz, which gives 34.95 TFLOPS. The question behind this project is how
much of that rate a program can actually deliver.

The saturation scenes answer that question with exact counts. In the trisat
scene every ray passes inside the bounding box of every triangle and misses
every triangle, so each ray performs exactly N triangle tests for N
triangles. The boxcount scene sends rays through custom AABB geometry with an
empty intersection program, and a hardware counter records how many times the
program ran. The counter values match the counts from construction on both
GPUs, so the denominators in the rates below are measured counts and not
estimates.

Two conversion assumptions apply to the TFLOPS column. A triangle test costs
about 46 floating point operations under the standard watertight intersection
count. A box test costs about 17 operations under the slab test count. The
tests per second column does not depend on either assumption. REPORT_RTPEAK.md
derives both numbers and lists all eight measurement paths.

### RTX 4060 results

RTX 4060, 24 SMs, sustained saturation clock 2895 MHz, driver 580.88.

| Path | Tests per second | Tests per SM per clock |
|---|---|---|
| OptiX triangles | 51.2 G | 0.736 |
| OptiX clusters | 50.1 G | 0.721 |
| OptiX custom AABBs | 48.7 G | 0.700 |
| Vulkan rayQuery triangles | 59.2 G | 0.852 |
| Vulkan pipeline custom AABBs | 44.9 G | 0.646 |
| Vulkan NV clusters | 60.2 G | 0.867 |
| DXR inline RayQuery | 58.1 G | 0.836 |
| OptiX DMM, base triangles | 19.8 G base tests | 0.285 |

The DMM row counts base triangle tests only. The nominal micro triangle count
for DMM is not work the hardware performs, so this table does not use it.

The fastest delivered rate on the RTX 4060 is 60.2 G tests per second through
Vulkan triangle clusters. At 46 floating point operations per test that rate
equals 2.77 TFLOPS. The 35 TFLOPS spec sheet number needs 4 tests per SM per
clock sustained through a full launch. No API path measured here gets past
0.87 tests per SM per clock. Nsight Compute profiles of the saturation runs
show the SM issue slots mostly idle and the RT pipeline as the bottleneck, with
memory traffic under 1.3 percent.

### NVIDIA L4 results on Colab

NVIDIA L4, 58 SMs, clock 2040 MHz, driver 580.82.07, CUDA 13.0. The run
report is results/colab_l4_2026-12-09.txt. The correctness suite passed with
18 of 18 checks.

| Scene | Tests per second | Tests per SM per clock |
|---|---|---|
| OptiX triangles, trisat 262144 | 90.5 G | 0.765 |
| OptiX clusters, 1024 clusters of 85 triangles | 96.8 G | 0.818 |
| OptiX custom AABBs, boxsat 1024 | 75.0 G candidates | 0.684 |
| OptiX DMM, base triangles | 33.7 G base tests | 0.285 |

The boxcount scene recorded a counter value of 3145728 candidates, and the
expected count from construction is also 3145728. The counter check passed.

The L4 delivers more tests per second than the RTX 4060 because it has 58 SMs
instead of 24. Per SM per clock the two GPUs deliver similar rates. Triangles
run at 0.765 tests per SM per clock on the L4 and 0.736 on the RTX 4060.
Clusters run at 0.818 on the L4 and 0.721 on the RTX 4060 through OptiX. Both
GPUs are Ada generation parts with the same RT core design, and the measured
rates match that fact. The highest absolute rate measured on either GPU is
96.8 G tests per second from OptiX clusters on the L4.

## Reports

- REPORT_RTPEAK.md. The RT peak derivation, all eight RTX 4060 measurement
  paths, the conversion arithmetic and the L4 update.
- REPORT_RESEARCH.md. Computational experiments on top of the engine, with the
  failed approaches recorded next to the working ones.
- REPORT.md, REPORT_PHASE2.md, REPORT_EXTREME.md, ARCHITECTURE.md and
  RESEARCH_NOTES.md. Earlier phases of the engine work.
- COLAB.md. Colab setup and the fixes each Colab failure required.

## Status

The correctness suite passes on Windows and on Colab. Engine versions v0.1 to
v1.2 are tagged in git. The peak throughput study is v2.0. The Colab portability
work is v2.1 to v2.5. OptiX loads at runtime through dlopen on Linux and
LoadLibrary on Windows. No target links an OptiX library at build time.