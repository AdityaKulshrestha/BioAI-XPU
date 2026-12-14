#!/usr/bin/env bash
# Serve nvidia/Nemotron-3-Embed-1B-BF16 on one XPU, validate it, run the vLLM embedding benchmark, stop.
# usage: run_embed.sh [xpu_index=0] [port=8101]     results: results/embed_bench.json
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-0}; PORT=${2:-8101}; M=nvidia/Nemotron-3-Embed-1B-BF16
mkdir -p results data
[ -f data/ShareGPT_V3_unfiltered_cleaned_split.json ] || curl -L -o data/ShareGPT_V3_unfiltered_cleaned_split.json \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
trap 'scripts/stop.sh embed' EXIT
scripts/serve.sh embed $PORT $GPU $M --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 --trust-remote-code
python3 scripts/validate_embed.py $PORT $M | tee results/embed_validation.txt
# Embedding benchmark (vLLM docs: "Embedding Benchmark")
vllm bench serve --model $M --port $PORT --backend openai-embeddings --endpoint /v1/embeddings \
  --dataset-name sharegpt --dataset-path data/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts ${NUM_PROMPTS:-500} --max-concurrency ${CONCURRENCY:-32} \
  --save-result --result-dir results --result-filename embed_bench.json 2>&1 | tee results/embed_bench.txt
