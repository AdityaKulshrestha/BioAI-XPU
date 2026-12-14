# NVIDIA Nemotron models on Intel XPU with vLLM

Serves and benchmarks three NVIDIA models with **vLLM 0.34.0 (XPU)** on Intel Arc Pro B70 (32 GB each, 4 cards on the test node).
None of the three is listed on the vLLM [XPU supported-models page](https://docs.vllm.ai/en/stable/models/hardware_supported_models/xpu/)
and none of their architectures (`NemotronH_Nano_Omni_Reasoning_V3`, `Ministral3Model`, `LlamaNemotronVLForSequenceClassification`) match its architecture column,
so each was smoke-tested (see Validation); all three passed.

| Model | HF id | Type | Cards | Benchmark (vLLM docs section) |
|---|---|---|---|---|
| Nemotron-3-Nano-Omni 30B-A3B Reasoning | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | omni VLM (MoE + Mamba), image/video/audio+text | 4 (TP=4; 62 GB of bf16 weights) | Custom Image Dataset, OCR images |
| llama-nemotron-rerank-vl-1b-v2 | `nvidia/llama-nemotron-rerank-vl-1b-v2` | multimodal reranker | 1 | Reranker Benchmark (`random-rerank`) |
| Nemotron-3-Embed-1B | `nvidia/Nemotron-3-Embed-1B-BF16` | text embedding (2048-d, L2-normalised) | 1 | Embedding Benchmark |

## Prerequisites
- Intel GPU(s) with Level Zero driver (`sycl-ls`), 1 card for embed/rerank, 4 for the omni model (or use the `-FP8` checkpoint with `--quantization`/fewer cards, untested)
- vLLM with XPU support, with `vllm` on your `PATH` (activate its environment first). Install by following the official guide: <https://docs.vllm.ai/en/stable/getting_started/installation/gpu/#intel-xpu_1> (validated here with vLLM 0.34.0).
- Model weights in the HF cache (`HF_HUB_CACHE`); on first use they are downloaded (`HF_HUB_OFFLINE=0`). Omni is ~62 GB, so first load from NFS takes ~10 min plus Triton/Mamba kernel warm-up (~4 min); later starts are faster.

## Run: one command per model (serve, validate, benchmark, stop)
```bash
cd vllm-nemotron
export HF_HUB_CACHE=/path/to/huggingface/hub        # where the models live
scripts/run_embed.sh  0 8101        # <xpu index> <port>  -> results/embed_*.{txt,json}
scripts/run_rerank.sh 1 8102        #                      -> results/rerank_*.{txt,json}
scripts/run_omni.sh 0,1,2,3 8103    # <xpu list>          -> results/omni_*.{txt,json}  (needs the 4 cards free)
# on a cluster, run these through your scheduler on a node with the GPUs
```
Tunables: `NUM_PROMPTS`, `CONCURRENCY` (all), `INPUT_LEN`, `BATCH` (rerank), `MAX_LEN`, `MAX_SEQS`, `OUT_LEN` (omni).

### Serve manually
```bash
scripts/serve.sh <name> <port> <xpu list> <model> [vllm serve args]    # background, waits for /health; log in logs/<name>.log
scripts/stop.sh <name>
```
Exact flags used:
```bash
# embedding
vllm serve nvidia/Nemotron-3-Embed-1B-BF16 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 --trust-remote-code
# reranker (the Score/Rerank API does NOT apply the checkpoint template automatically; pass it)
vllm serve nvidia/llama-nemotron-rerank-vl-1b-v2 --runner pooling --trust-remote-code --dtype bfloat16 \
  --max-model-len 10240 --chat-template <snapshot>/chat_template.jinja --gpu-memory-utilization 0.85
# omni
ZE_AFFINITY_MASK=0,1,2,3 vllm serve nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 4 --max-model-len 16384 --max-num-seqs 32 --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image": 1}' --allowed-local-media-path / --reasoning-parser nemotron_v3
```
`VLLM_WORKER_MULTIPROC_METHOD=spawn` is required on XPU (set by `serve.sh`). Audio/video input for omni needs `pip install "vllm[audio]"`; not tested here.

## Requests
```bash
# embeddings: add "query: " / "passage: " prefixes
curl localhost:8101/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"nvidia/Nemotron-3-Embed-1B-BF16","input":["query: capital of France?","passage: Paris is the capital of France."]}'
# rerank (text or {"content":[{"type":"image_url",...}]} documents)
curl localhost:8102/rerank -H 'Content-Type: application/json' \
  -d '{"model":"nvidia/llama-nemotron-rerank-vl-1b-v2","query":"robots and AI","documents":["AI enables robots to act autonomously.","Paris is in France."]}'
# omni chat with an image (OpenAI format); set "chat_template_kwargs":{"enable_thinking":false} to skip reasoning
```

## Benchmarks (what is measured)
Commands follow the vLLM [Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) docs:

| Model | Command (abridged) | Dataset |
|---|---|---|
| Embed | `vllm bench serve --backend openai-embeddings --endpoint /v1/embeddings --dataset-name sharegpt` | ShareGPT (downloaded by `run_embed.sh`) |
| Rerank | `vllm bench serve --backend vllm-rerank --endpoint /v1/rerank --dataset-name random-rerank --random-input-len 512 --random-batch-size 5` | synthetic (the only supported one) |
| Omni | `vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --dataset-name custom_image --dataset-path data/ocr/ocr_image_data.jsonl --custom-ensure-client-side-data` | 100 OCR images from [echo840/OCRBench](https://huggingface.co/datasets/echo840/OCRBench) (`scripts/prepare_ocr_data.py`) |

## Results (1 run, Arc Pro B70, vLLM 0.34.0)
| Model | Config | Requests | Throughput | Latency |
|---|---|---|---|---|
| Embed 1B | concurrency 32, 500 ShareGPT prompts (106k tokens) | 500/500 ok | 238 req/s, 50.7k tok/s | mean E2E 130 ms, p99 217 ms |
| Rerank VL 1B | concurrency 16, 100 requests x 5 docs x ~512 tokens | 100/100 ok | 18.4 req/s (92 docs/s), 47.5k tok/s | mean E2E 789 ms, p99 1035 ms |
| Omni 30B-A3B, TP=4 | concurrency 8, 100 OCR images, 64 output tokens max | 100/100 ok | 5.2 req/s, 333 output tok/s | mean TTFT 374 ms, mean TPOT 17.7 ms |

Raw outputs: `results/*.txt|json`. The embed run is short (2 s); raise `NUM_PROMPTS` for steadier numbers.

## Validation (functional checks, `results/*_validation.txt`)
- **Embed:** dim 2048, norms 1.0000; each query's top-scored passage is the correct one (0.58 vs <=0.07 for the others).
- **Rerank:** the relevant document ranks first on both `/rerank` and `/v1/rerank` (0.317 vs ~0.0005).
- **Omni:** OCR accuracy 28/30 (93.3%) on OCRBench text-recognition samples (case/punctuation-insensitive match), thinking disabled.

Notes: single run per model, one concurrency level; not a tuned configuration. Only image input was exercised for omni.
