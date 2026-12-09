# Running the RT-peak benchmark on Google Colab

The benchmark that measured **51.2 G exact-count tri-tests/s** on the RTX 4060
(`rtpeak_demo`, OptiX) builds and runs on Linux/Colab. The Vulkan/DXR apps are
Windows-only and are skipped on Linux (CMake `if(WIN32)` guard).

## 1. Pick the right Colab GPU

Runtime → Change runtime type → **L4** (Ada sm_89, RT cores — same generation
as the RTX 4060 reference numbers below). T4 (sm_75) will need an sm_75 PTX
rebuild; **A100/H100 have no RT cores** and OptiX context creation will fail.

## 2. Get the code into Colab

Either push this repo to GitHub and clone, or zip the repo folder (excluding
`build/` and `.git/`) and upload the zip to Google Drive. Then in Colab:

```python
from google.colab import drive
drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/rtcc.zip -d /content/
# or: !git clone https://github.com/<you>/RTCoreCompute.git
```

## 3. Build + run (one cell)

```python
!bash /content/RTCoreCompute/colab/run_benchmark.sh
```

or open `colab/RTCoreCompute_Colab.ipynb` and run all cells.

The script installs build tools if missing, fixes the NVML linker symlink,
builds `rtpeak_demo` + `rtcc_test` (Release), then runs:

- `rtcc_test` — engine correctness (expect: `18 checks, 0 failures -> PASS`)
- `trisat 262144` — headline exact-count tri-test rate (RTX 4060 reference: 51.2 G/s)
- `trivial` / `rootmiss` — short-ray controls
- `boxcount` + `boxsat` — exact-count AABB candidates with hardware-counter validation
- `dmmsat` / `clusat` — optional DMM/cluster paths

## Expected reference numbers (RTX 4060, for comparison)

| Run | RTX 4060 measured |
|---|---|
| trisat 262144 (OptiX) | 51.2 G tri-tests/s, validation PASS |
| boxcount 64 | counter exact (3,145,728) PASS |
| boxsat 1024 | 48.7 G candidates/s |

L4 has more SMs at a lower boost clock, so absolute rates will differ;
compare tests/SM/clock (printed by the benchmark) for the per-SM figure
(RTX 4060: 0.736/SM/clock).

## Troubleshooting

- `libnvidia-ml.so not found` at link: CMake prefers
  `/usr/lib64-nvidia/libnvidia-ml.so` (Colab driver runtime) and the script
  symlinks a fallback; check `ldconfig -p | grep nvidia-ml`.
- OptiX is **loaded at runtime, not linked**: `optixInit()` dlopens
  `libnvoptix.so.1` and dispatches through the OptiX function table (the
  vendored stub headers). There is intentionally no link-time OptiX library
  to find - `ldd` on the binary should **not** list libnvoptix. Verify the
  runtime is discoverable with `ldconfig -p | grep nvoptix` (expect
  `/usr/lib64-nvidia/libnvoptix.so.1` on Colab).
- OptiX errors (`OPTIX_ERROR_INVALID_VALUE` / version mismatch): driver too
  old for the vendored OptiX 9.0 headers (needs driver ≥ 560 for OptiX 9.0).
  Use the newest Colab runtime image.
- `nvcc` arch errors on non-L4 GPUs: this build targets sm_89. On T4, edit
  `compute_89`→`compute_75` in CMakeLists.txt (`-arch=compute_89` PTX rule and
  `CUDA_ARCHITECTURES 89`) and rebuild.