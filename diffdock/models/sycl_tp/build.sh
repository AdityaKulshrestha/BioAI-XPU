#!/bin/bash
# Build the SYCL extension with the oneAPI 2026.1 icpx against the torch-xpu headers.
# Run on a machine with the Intel GPU stack. The oneAPI env is sourced ONLY for this build: sourcing it
# before `import torch` breaks torch's bundled libsycl/libur_loader, so python is called before sourcing.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUTDIR=${OUTDIR:-$HERE}  # set OUTDIR to build somewhere else (e.g. while another run imports the current .so)
mkdir -p $OUTDIR
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
[ -f $ROOT/venv/bin/activate ] && source $ROOT/venv/bin/activate
TORCH=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))" 2>/dev/null)
PYINC=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")
PYBIND=$(python -c "import pybind11;print(pybind11.get_include())" 2>/dev/null || true)
EXT=$(python -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" >/dev/null 2>&1
icpx -fsycl -O3 -std=c++20 -fPIC -shared \
  -DTORCH_EXTENSION_NAME=fused_tp_sycl -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=1 \
  -I$TORCH/include -I$TORCH/include/torch/csrc/api/include -I$PYINC ${PYBIND:+-I$PYBIND} \
  $HERE/fused_tp_sycl.cpp -o $OUTDIR/fused_tp_sycl$EXT \
  -L$TORCH/lib -ltorch -ltorch_cpu -ltorch_xpu -lc10 -lc10_xpu -ltorch_python -Wl,-rpath,$TORCH/lib
echo built $OUTDIR/fused_tp_sycl$EXT
