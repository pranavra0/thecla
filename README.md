# Thecla

Thecla streams long-form drafts from a base language model. The Python backend formats each brief as the start of a manuscript and sends it to an OpenAI-compatible completion endpoint. The Effect UI frontend renders the stream as it arrives. The default pipeline makes one completion call. Optional instruction-model stages can prepare a document context and evaluate the draft.

## Local development

Requires Python 3.11+, uv, and Node.js 22.12+. Install vLLM in a workspace-local environment using the [inference setup guide](docs/model-setup.md).

**Inference server**

```sh
.venv-vllm/bin/vllm serve Qwen/Qwen2.5-0.5B \
  --host 127.0.0.1 --port 8080 --served-model-name local-base \
  --dtype half --max-model-len 8192 --gpu-memory-utilization 0.5 \
  --generation-config vllm
```

**Application**

```sh
uv sync --locked
npm --prefix frontend ci
npm --prefix frontend run build
uv run uvicorn thecla.server:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Thecla defaults to `http://127.0.0.1:8080/v1` and the `local-base` model alias. llama.cpp and other compatible servers use the same adapter.

## Documentation

- [Inference setup and alternative servers](docs/model-setup.md)
- [Pipeline profiles, configuration, and checks](docs/configuration.md)
- [Benchmarking](docs/benchmarking.md)
- [Research and local experiment results](RESEARCH.md)
