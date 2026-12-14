#!/usr/bin/env bash
# Clean install of Boltz for Intel XPU into ./venv
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null; then
  uv venv --python 3.11 --clear venv
  uv pip install --python venv/bin/python torch --index-url https://download.pytorch.org/whl/xpu
  uv pip install --python venv/bin/python -e .
else
  python3.11 -m venv venv
  venv/bin/pip install torch --index-url https://download.pytorch.org/whl/xpu
  venv/bin/pip install -e .
fi

venv/bin/python -c "import torch; assert torch.xpu.is_available(), 'XPU not available'; print('XPU OK:', torch.xpu.get_device_name(0))"
