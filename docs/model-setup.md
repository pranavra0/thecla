# Inference setup

Thecla uses the OpenAI-compatible `/v1/completions` endpoint for native base-model continuation. Its default inference server is vLLM. Any compatible server can serve the same pipeline by exposing the configured URL and model alias.

## vLLM on Linux with NVIDIA CUDA

From the workspace root, install into a separate virtual environment. vLLM brings its own PyTorch and accelerator dependencies. The app's `uv sync` manages `.venv`, and the inference environment lives in `.venv-vllm`.

```sh
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python 'vllm==0.34.0' --torch-backend=cu130
```

Run the vLLM command in the [quick start](../README.md). A cold start downloads the base checkpoint from Hugging Face and compiles GPU kernels. Wait for the server to report startup complete before sending requests. Add `--revision 060db6499f32faf8b98477b0a26969ef7d8b9987` to pin the example checkpoint. Use `--gpu-memory-utilization` to bound the fraction of GPU memory vLLM reserves. [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)

For other hardware, install the appropriate vLLM backend in the same environment. On CPU, select a wheel that supports the host's glibc version and set the serve command's dtype to match its supported instructions. [vLLM CPU installation](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/)

## llama.cpp

Start `llama-server` with a base GGUF. This command exposes the same endpoint and alias as the vLLM quick start.

```sh
llama-server --model /path/to/base.gguf --alias local-base \
  --host 127.0.0.1 --port 8080 -c 8192
```

The quantized Qwen checkpoint used in the original experiment is about 400 MB. [Example base GGUF](https://huggingface.co/tinyopsec/Qwen2.5-0.5B-GGUF/resolve/90fa7cf635e8c7d17456ccb2a5399620af2edda4/model-Q4_K_M.gguf?download=true), [llama.cpp server docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Existing inference server

Set `provider.base_url`, `provider.model`, and optionally `provider.api_key_env`, then pass that profile as `THECLA_CONFIG` when starting the application. Programs that need another inference protocol can supply their own implementation of the typed `Generator` interface. [Provider configuration](configuration.md#provider), [Generator interface](../thecla/inference.py)

For the default local server, check readiness and send a short native completion:

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-base","prompt":"The lights flickered","max_tokens":16}'
```

Inspect the inference server's logs if startup or generation fails. Verify that its model alias matches the config and that the model's context window fits the prompt and generation budget.
