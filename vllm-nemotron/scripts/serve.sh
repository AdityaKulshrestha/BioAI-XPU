#!/usr/bin/env bash
# Start `vllm serve` (native vLLM-XPU venv) in the background and wait until it is healthy.
# usage: serve.sh <name> <port> <ze_affinity_mask> <model> [vllm serve args...]
# Writes logs/<name>.log and logs/<name>.pid. Stop with stop.sh <name>.
# env: (requires `vllm` on PATH) WAIT_ITERS (x10 s, default 180)
set -euo pipefail
NAME=$1; PORT=$2; MASK=$3; MODEL=$4; shift 4
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HERE/logs"

ZE_AFFINITY_MASK=$MASK VLLM_WORKER_MULTIPROC_METHOD=spawn \
  setsid vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" "$@" \
  > "$HERE/logs/$NAME.log" 2>&1 < /dev/null &
PID=$!
echo $PID > "$HERE/logs/$NAME.pid"

echo "waiting for $NAME (pid $PID) on port $PORT ..."
for i in $(seq 1 "${WAIT_ITERS:-180}"); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "$NAME ready after $((i*10))s"; exit 0; fi
  if ! kill -0 $PID 2>/dev/null; then echo "server exited:"; tail -60 "$HERE/logs/$NAME.log"; exit 1; fi
  sleep 10
done
echo "timeout waiting for $NAME"; tail -60 "$HERE/logs/$NAME.log"; exit 1
