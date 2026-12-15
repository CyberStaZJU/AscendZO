#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
SOC="${SOC_VERSION:-Ascend910B4}"
CANN="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"

echo "[1/3] Building Ascend C kernel library (SOC=${SOC})..."
rm -rf "$ROOT/build"
cmake -S "$ROOT" -B "$ROOT/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSOC_VERSION="$SOC" \
  -DASCEND_CANN_PACKAGE_PATH="$CANN" \
  -DRUN_MODE=npu
cmake --build "$ROOT/build" -j8

echo "[2/3] Building PyTorch torch_npu pybind11 extension..."
TORCH_DIR=$("$PY" -c "import torch, os; print(os.path.dirname(torch.__file__))")
NPU_DIR=$("$PY" -c "import torch_npu, os; print(os.path.dirname(torch_npu.__file__))")
PY_INC=$("$PY" -c "import sysconfig; print(sysconfig.get_path('include'))")
EXT_SUFFIX=$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
ABI=$("$PY" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")

g++ -O3 -shared -fPIC -std=c++17 \
  -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
  -DTORCH_EXTENSION_NAME=zo_ascendc_ext \
  -I"$PY_INC" \
  -I"$TORCH_DIR/include" \
  -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$NPU_DIR/include" \
  -I"$CANN/include" \
  "$ROOT/csrc/zo_ascendc_binding.cpp" \
  -Wl,--whole-archive "$ROOT/build/lib/libzo_ascendc_kernels.a" -Wl,--no-whole-archive \
  -L"$TORCH_DIR/lib" -ltorch -ltorch_cpu -ltorch_python -lc10 \
  -L"$NPU_DIR/lib" -ltorch_npu \
  -L"$CANN/lib64" -lruntime -lascendcl -lstdc++ \
  -Wl,-rpath,"$TORCH_DIR/lib:$NPU_DIR/lib:$CANN/lib64" \
  -o "$ROOT/zo_ascendc_ext${EXT_SUFFIX}"

echo "[3/3] Built: $ROOT/zo_ascendc_ext${EXT_SUFFIX}"
