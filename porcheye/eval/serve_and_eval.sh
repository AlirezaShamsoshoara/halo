#!/usr/bin/env bash
# The PorchEye eval in one command, inside Halo's public vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0):
#
#   bash porcheye/eval/serve_and_eval.sh <model> <out.json> [extra eval flags]
#
# Serves <model> (a Hub id or a local path) with vLLM on this GPU, scores it on the public PorchEye test set with
# `python -m porcheye.eval.run`, and stops the server. Run it from the root of a clean checkout. It downloads
# only public files and logs nothing anywhere. Example extra flags: --seed 1, --per-source 80.
set -euo pipefail

model="$1"
out="$2"
shift 2
port="${PORCHEYE_PORT:-8000}"

vllm serve "$model" --served-model-name porcheye --port "$port" --max-model-len 32768 \
    --limit-mm-per-prompt '{"image": 18}' --gpu-memory-utilization 0.9 > "${out%.json}.vllm.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT

for _ in $(seq 360); do
    if curl -sf "http://localhost:$port/health" > /dev/null; then
        break
    fi
    if ! kill -0 "$server" 2>/dev/null; then
        echo "vLLM exited before it was ready; see ${out%.json}.vllm.log" >&2
        exit 1
    fi
    sleep 5
done

python -m porcheye.eval.run --backend vllm --model porcheye --base-url "http://localhost:$port/v1" \
    --dataset Crashbandicoote2/porcheye-eval --split test --workers 32 --out "$out" "$@"
