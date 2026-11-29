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
prefix_cache=(--enable-prefix-caching)
if [[ "${THECLA_VLLM_PREFIX_CACHE:-1}" == 0 ]]; then
  prefix_cache=(--no-enable-prefix-caching)
fi
exec .venv-vllm/bin/vllm serve .models/qwen3-8b-base.Q4_K_M.gguf \
  --tokenizer .models/qwen3-8b-base-tokenizer --hf-config-path .models/qwen3-8b-base-tokenizer \
  --served-model-name Qwen/Qwen3-8B-Base --host 127.0.0.1 --port 8001 \
  --dtype half --enforce-eager \
  --max-model-len "${THECLA_VLLM_CONTEXT_TOKENS:-2048}" \
  --max-num-seqs "${THECLA_VLLM_MAX_SEQS:-8}" \
  --max-num-batched-tokens "${THECLA_VLLM_BATCH_TOKENS:-256}" \
  --gpu-memory-utilization "${THECLA_VLLM_GPU_UTILIZATION:-0.84}" \
  --kv-cache-memory-bytes "${THECLA_VLLM_KV_CACHE_BYTES:-402653184}" \
  "${prefix_cache[@]}"
