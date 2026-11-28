# Inference setup

Thecla uses OpenAI-compatible `/v1/chat/completions` for instruct models and `/v1/completions` for native base-model continuation. vLLM and llama.cpp can expose either endpoint with the model alias configured in the profile.

## vLLM on Linux with NVIDIA CUDA

From the workspace root, install into a separate virtual environment. vLLM brings its own PyTorch and accelerator dependencies. The app's `uv sync` manages `.venv`, and the inference environment lives in `.venv-vllm`.

```sh
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python 'vllm==0.34.0' --torch-backend=cu130
```

Run the vLLM command in the quick start on a GPU with room for the instruct checkpoint and its context cache. A cold start downloads the checkpoint and compiles GPU kernels. Wait for the server to report startup complete before sending requests. For a smaller GPU, use a quantized instruct checkpoint with llama.cpp. [Quick start](../README.md), [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)

For other hardware, install the appropriate vLLM backend in the same environment. On CPU, select a wheel that supports the host's glibc version and set the serve command's dtype to match its supported instructions. [vLLM CPU installation](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/)

## llama.cpp

Start `llama-server` with a chat-capable GGUF under the default alias.

```sh
llama-server --model /path/to/instruct.gguf --alias local-instruct \
  --host 127.0.0.1 --port 8080 -c 8192
```

For native completion profiles, serve a base GGUF and use the profile's model alias. The quantized Qwen checkpoint used in the original smoke experiment is about 400 MB. [Example base GGUF](https://huggingface.co/tinyopsec/Qwen2.5-0.5B-GGUF/resolve/90fa7cf635e8c7d17456ccb2a5399620af2edda4/model-Q4_K_M.gguf?download=true), [llama.cpp server docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Existing inference server

Set `provider.base_url`, `provider.model`, and optionally `provider.api_key_env`, then pass that profile as `THECLA_CONFIG` when starting the application. Programs that need another inference protocol can supply their own implementation of the typed `Generator` interface. [Provider configuration](configuration.md#provider), [Generator interface](../thecla/inference.py)

Check readiness and send a short chat request.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-instruct","messages":[{"role":"user","content":"Continue: The lights flickered."}],"max_completion_tokens":32}'
```

Inspect the inference server's logs if startup or generation fails. Verify that its model alias matches the config and that the model's context window fits the prompt and generation budget.

## Local long context on 8 GiB

Use the CUDA build of llama.cpp b12816 for the tested profile. Download the instruct weights
and tokenizer used by the profile. [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12816)

```sh
mkdir -p benchmark-runs/models
curl -fL 'https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf' \
  -o benchmark-runs/models/qwen3-8b-instruct.gguf
curl -fL 'https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/tokenizer.json' \
  -o benchmark-runs/models/qwen3-tokenizer.json
```

Use the launch command in the quick start. It allocates one 40,960-token slot with
4-bit key and value caches and disables the inference server's context shifting. Input,
output, and chat framing share that slot. The profile reserves 64 framing tokens and defaults
to an 8,192-token output allowance. For a source around 32K tokens, set an output allowance of
4,096 tokens or less to leave room for the assignment. Keep the provider bound to localhost.
[Quick start](../README.md), [llama.cpp server flags](https://github.com/ggml-org/llama.cpp/blob/b12816/tools/server/README.md)

## Qwen3-8B long-form benchmark

The matched profiles use the Qwen3-8B base and post-trained checkpoints, both quantized to Q4_K_M. For the optional blind review, use Gemma 3 4B IT Q4_K_M. The shipped profiles use a tokenizer from the base checkpoint and reserve 16 tokens for native completion and 64 tokens for chat framing. Download the pinned model artifacts and tokenizer.

```sh
mkdir -p benchmark-runs/models
curl -fL 'https://huggingface.co/mradermacher/Qwen3-8B-Base-GGUF/resolve/11c0eaa7581c2cedab123814f676ff44da1bc7b0/Qwen3-8B-Base.Q4_K_M.gguf' \
  -o benchmark-runs/models/qwen3-8b-base.gguf
curl -fL 'https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf' \
  -o benchmark-runs/models/qwen3-8b-instruct.gguf
curl -fL 'https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/tokenizer.json' \
  -o benchmark-runs/models/qwen3-tokenizer.json
curl -fL 'https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/d0976223747697cb51e056d85c532013931fe52e/gemma-3-4b-it-Q4_K_M.gguf' \
  -o benchmark-runs/models/gemma-3-4b-it.gguf
export THECLA_QWEN_TOKENIZER="$PWD/benchmark-runs/models/qwen3-tokenizer.json"
```

The llama.cpp b12816 CUDA build can run these models on an 8 GiB RTX 3070 Ti Laptop GPU, one model resident at a time. Create a llama.cpp preset using absolute model paths and the model aliases from the profiles. A single slot gives each request the full configured context. The router loads and unloads checkpoints during a run, so record model swaps when comparing latency.

```ini
version = 1

[qwen3-8b-base]
model = /absolute/path/benchmark-runs/models/qwen3-8b-base.gguf

[qwen3-8b-instruct]
model = /absolute/path/benchmark-runs/models/qwen3-8b-instruct.gguf

[gemma-3-4b-it]
model = /absolute/path/benchmark-runs/models/gemma-3-4b-it.gguf
```

```sh
llama-server --models-preset benchmark-runs/models/router.ini --models-max 1 \
  --host 127.0.0.1 --port 8080 -c 8192 -np 1 -ngl 999 -fa on \
  --no-cache-prompt --cache-ram 0 --reasoning off
```

Match the llama.cpp binary to the host's glibc, C++ runtime and CUDA driver. The benchmark used the b12816 CUDA 12.8 release with an isolated Ubuntu 24.04 userspace runtime on an Ubuntu 22.04 WSL host. [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12816), [router and server options](https://github.com/ggml-org/llama.cpp/blob/b12816/tools/server/README.md)

## Larger checkpoints and remote serving

| Candidate | Practical test |
| --- | --- |
| Qwen3-14B-Base | Same-family scale-up. A Q4 checkpoint needs more than 8 GiB after context and runtime overhead. Try it with the same briefs and tokenizer configuration on a larger GPU. |
| OLMo 2 13B | Cross-family base-model check at a size that can run quantized on a mid-range GPU. Match the tokenizer and draw a separate quality comparison. |
| OLMo 2 32B | The base family and size in HALO’s main experiment. BF16 weights alone take about 64 GB. Use a larger GPU, tensor parallelism or quantization, and record how the deployment differs from HALO's. |

[Qwen3-14B-Base](https://huggingface.co/Qwen/Qwen3-14B-Base), [OLMo 2 13B](https://huggingface.co/allenai/OLMo-2-1124-13B), [OLMo 2 32B](https://huggingface.co/allenai/OLMo-2-0325-32B), [HALO](https://arxiv.org/html/2609.31876v1)

For more memory or higher precision, a provisioned GPU can run the same vLLM OpenAI-compatible server. A Runpod Pod gives control of the model, precision, context and cache settings. Hugging Face Inference Endpoints offers vLLM and custom containers on dedicated instances. Together exposes a text-completion API and dedicated deployments. Verify the exact base checkpoint, native completion, seeds and streamed usage before using a managed endpoint for comparisons. These hosted paths were investigated through provider documentation. The measured experiment used local inference. [vLLM API](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/), [Runpod Pods](https://docs.runpod.io/pods/overview), [Hugging Face vLLM endpoints](https://huggingface.co/docs/inference-endpoints/en/engines/vllm), [Together completions](https://docs.together.ai/reference/completions), [Together dedicated endpoints](https://docs.together.ai/docs/dedicated-endpoints/overview)
