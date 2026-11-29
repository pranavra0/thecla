#!/usr/bin/env bash
set -eu

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ ! -x .venv-vllm/bin/vllm ]]; then
  printf 'Install vLLM in .venv-vllm using the steps in README.md.\n' >&2
  exit 1
fi

if [[ ! -f .models/qwen3-8b-base.Q4_K_M.gguf || ! -d .models/qwen3-8b-base-tokenizer ]]; then
  printf 'Download the GGUF checkpoint and tokenizer using the steps in README.md.\n' >&2
  exit 1
fi

export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
exec .venv-vllm/bin/vllm serve .models/qwen3-8b-base.Q4_K_M.gguf \
  --tokenizer .models/qwen3-8b-base-tokenizer --hf-config-path .models/qwen3-8b-base-tokenizer \
  --served-model-name Qwen/Qwen3-8B-Base --host 127.0.0.1 --port 8001 \
  --dtype half --enforce-eager --max-model-len 2048 --max-num-seqs 8 \
  --max-num-batched-tokens 256 --gpu-memory-utilization 0.84 \
  --kv-cache-memory-bytes 402653184
