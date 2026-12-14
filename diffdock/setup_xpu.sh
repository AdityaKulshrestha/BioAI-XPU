#!/usr/bin/env bash
# Clean install of DiffDock-L for Intel XPU into ./venv, then (optionally) build the SYCL fused kernel.
# Env: ONEAPI_VARS=/path/to/oneapi/setvars.sh (needed only to build the SYCL kernel; default /opt/intel/oneapi/setvars.sh)
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null; then
  uv venv --python 3.11 --clear venv
  uv pip install --python venv/bin/python torch --index-url https://download.pytorch.org/whl/xpu
  uv pip install --python venv/bin/python -r requirements-xpu.txt
else
  python3.11 -m venv venv
  venv/bin/pip install torch --index-url https://download.pytorch.org/whl/xpu
  venv/bin/pip install -r requirements-xpu.txt
fi

venv/bin/python -c "import torch; print('XPU OK:', torch.xpu.get_device_name(0)) if torch.xpu.is_available() else print('WARNING: no XPU visible on this host (fine for install on a login node)')"

# Model weights (DiffDock-L v1.1) if missing
if [ ! -d workdir/v1.1/score_model ]; then
  mkdir -p workdir && curl -L https://github.com/gcorso/DiffDock/releases/download/v1.1/diffdock_models.zip -o workdir/m.zip \
    && (cd workdir && python3 -m zipfile -e m.zip v1.1 && rm m.zip)
fi

# SYCL kernel is optional; run_xpu.sh falls back to pure PyTorch if the .so is absent.
if [ -f "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" ]; then
  bash models/sycl_tp/build.sh || echo "SYCL build failed; falling back to pure PyTorch path"
else
  echo "oneAPI not found (set ONEAPI_VARS); using the prebuilt .so if present"
fi
