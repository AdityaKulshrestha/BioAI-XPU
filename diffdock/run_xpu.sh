#!/usr/bin/env bash
# Usage: ./run_xpu.sh [inference.py args]
# Defaults: data/protein_ligand_example.csv -> out/, 10 samples, batch size 10.
# Runs the optimized configuration (SYCL fused tensor product + bf16 TP/MLP + fused scatter/MLP + no-sync helpers).
# DD_SAFE=1 selects the plain fp32 PyTorch path (no SYCL kernel, no bf16).
set -euo pipefail
cd "$(dirname "$0")"
source venv/bin/activate

if ! ls models/sycl_tp/fused_tp_sycl*.so >/dev/null 2>&1; then
  echo "SYCL kernel not built; using pure PyTorch path (run setup_xpu.sh with oneAPI to build it)" >&2
  DD_SAFE=1
fi
if [ "${DD_SAFE:-0}" != "1" ]; then
  export DD_FUSED=1 DD_SYCL=1 DD_BF16_TP=1 DD_FUSE_SCATTER=1 DD_FUSE_MLP=1 DD_NOSYNC=1 DD_GPUCROP=1 DD_PREFETCH=3
fi
if [ $# -eq 0 ]; then
  set -- --protein_ligand_csv data/protein_ligand_example.csv --out_dir "${DIFFDOCK_OUT:-out}" \
         --samples_per_complex 10 --batch_size 10
fi
NUMA=()
command -v numactl >/dev/null && [ -n "${NUMA_NODE:-}" ] && NUMA=(numactl --cpunodebind="$NUMA_NODE" --membind="$NUMA_NODE")
exec "${NUMA[@]}" python inference.py --config default_inference_args.yaml "$@"
