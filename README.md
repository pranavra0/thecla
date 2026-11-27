# Thecla

Thecla writes and transforms prose from a single natural-language prompt. Ask it to draft, make stiff prose more natural, rewrite, copyedit, adapt a voice, or continue an excerpt. Paste any source text or style example below your instructions in the same field. The Effect UI streams the result from a modular Python pipeline. The default profile makes one chat call. Native completion, document compilation, rolling continuation, assembly, and evaluation profiles remain available for experiments.

## Local development

Requires Python 3.11+, uv, and Node.js 22.12+. Install vLLM in a workspace-local environment using the [inference setup guide](docs/model-setup.md).

**Inference server**

```sh
.venv-vllm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 8080 --served-model-name local-instruct \
  --dtype half --max-model-len 8192 \
  --generation-config vllm
```

**Application**

```sh
uv sync --locked
npm --prefix frontend ci
npm --prefix frontend run build
uv run uvicorn thecla.server:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The default profile uses `http://127.0.0.1:8080/v1` and the `local-instruct` alias. A quantized instruct checkpoint served through llama.cpp can use the same alias. Set `THECLA_CONFIG=configs/single.toml` to use the previous base completion profile with `local-base`.

## Documentation

- [Inference setup and alternative servers](docs/model-setup.md)
- [Pipeline profiles, configuration, and checks](docs/configuration.md)
- [Benchmarking](docs/benchmarking.md)
- [Research harness and agent workflow](docs/experiments.md)
- [Research and local experiment results](RESEARCH.md)
