#!/usr/bin/env bash
# Serve nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 (tensor parallel over XPUs), validate on OCR images,
# run the vLLM multimodal serving benchmark on an OCR image dataset, stop.
# usage: run_omni.sh [xpu_list=0,1,2,3] [port=8103]     results: results/omni_bench.json
# bf16 weights are ~62 GB, so they need >= 3 Arc Pro B70 (32 GB) cards; TP must divide the head counts, so use 4.
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS=${1:-0,1,2,3}; PORT=${2:-8103}; M=nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16
TP=$(echo "$GPUS" | awk -F, '{print NF}')
mkdir -p results
[ -f data/ocr/ocr_image_data.jsonl ] || python3 scripts/prepare_ocr_data.py 100
trap 'scripts/stop.sh omni' EXIT
scripts/serve.sh omni $PORT $GPUS $M --trust-remote-code --dtype bfloat16 --tensor-parallel-size $TP \
  --max-model-len ${MAX_LEN:-16384} --max-num-seqs ${MAX_SEQS:-32} --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image": 1}' --allowed-local-media-path / --reasoning-parser nemotron_v3
python3 scripts/validate_omni.py $PORT $M 30 | tee results/omni_validation.txt
# OCR benchmark: custom image dataset through the chat endpoint (vLLM docs: "Custom Image Dataset")
vllm bench serve --model $M --port $PORT --trust-remote-code \
  --backend openai-chat --endpoint /v1/chat/completions \
  --dataset-name custom_image --dataset-path data/ocr/ocr_image_data.jsonl --custom-ensure-client-side-data \
  --num-prompts ${NUM_PROMPTS:-100} --max-concurrency ${CONCURRENCY:-8} --custom-output-len ${OUT_LEN:-64} \
  --save-result --result-dir results --result-filename omni_bench.json 2>&1 | tee results/omni_bench.txt
