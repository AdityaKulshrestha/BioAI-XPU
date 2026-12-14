#!/usr/bin/env bash
# Usage: ./run_xpu.sh <input.yaml|dir> [extra `boltz predict` args]
set -euo pipefail
cd "$(dirname "$0")"
[ $# -ge 1 ] || { echo "usage: $0 <input.yaml|dir> [boltz predict args]"; exit 1; }
exec venv/bin/boltz predict "$@" --accelerator xpu --use_msa_server --out_dir "${BOLTZ_OUT:-out}"
