#!/usr/bin/env bash
# Serve nvidia/llama-nemotron-rerank-vl-1b-v2 on one XPU, validate it, run the vLLM reranker benchmark, stop.
# usage: run_rerank.sh [xpu_index=1] [port=8102]     results: results/rerank_bench.json
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-1}; PORT=${2:-8102}; M=nvidia/llama-nemotron-rerank-vl-1b-v2
HUB=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
TEMPLATE=$(ls "$HUB"/models--nvidia--llama-nemotron-rerank-vl-1b-v2/snapshots/*/chat_template.jinja | head -1)
mkdir -p results
trap 'scripts/stop.sh rerank' EXIT
# The Score/Rerank APIs do not apply the checkpoint template automatically: pass it explicitly.
scripts/serve.sh rerank $PORT $GPU $M --runner pooling --trust-remote-code --dtype bfloat16 \
  --max-model-len 10240 --chat-template "$TEMPLATE" --gpu-memory-utilization 0.85
python3 scripts/validate_rerank.py $PORT $M | tee results/rerank_validation.txt
# Reranker benchmark (vLLM docs: "Reranker Benchmark"; only random-rerank is supported)
vllm bench serve --model $M --port $PORT --backend vllm-rerank --endpoint /v1/rerank \
  --dataset-name random-rerank --tokenizer $M --trust-remote-code \
  --random-input-len ${INPUT_LEN:-512} --num-prompts ${NUM_PROMPTS:-500} --random-batch-size ${BATCH:-5} \
  --max-concurrency ${CONCURRENCY:-16} \
  --save-result --result-dir results --result-filename rerank_bench.json 2>&1 | tee results/rerank_bench.txt
