# Thecla

Thecla writes and transforms prose from a natural-language prompt. Ask it to draft, make stiff prose more natural, rewrite, copyedit, adapt a voice, or continue an excerpt. Use **Source and editing options** to provide a document separately. For a targeted revision, paste a unique excerpt and Thecla will apply the completed replacement while preserving the rest of the submitted source byte for byte.

## Local development

Requires Python 3.11+, uv, Node.js 22.12+, and a local inference server. For the tested 8 GiB NVIDIA setup, download the pinned Qwen3-8B Instruct GGUF and its tokenizer. [Model files and runtime](docs/model-setup.md#local-long-context-on-8-gib)

**Inference server**

```sh
llama-server --model benchmark-runs/models/qwen3-8b-instruct.gguf \
  --alias local-instruct --host 127.0.0.1 --port 8080 \
  -c 40960 -np 1 -ngl 999 -fa on -ctk q4_0 -ctv q4_0 \
  --cache-prompt --cache-ram 0 --reasoning off --no-context-shift
```

**Application**

```sh
uv sync --locked
npm --prefix frontend ci
npm --prefix frontend run build
export THECLA_QWEN_TOKENIZER="$PWD/benchmark-runs/models/qwen3-tokenizer.json"
THECLA_CONFIG=configs/local-long.toml uv run --locked uvicorn thecla.server:app \
  --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The long-context profile uses a single local chat call with a token budget and reuses a cached source prefix when the provider can. Set a smaller output limit in the editing options if you need more room for source. To use another chat endpoint with `local-instruct`, start the application without setting `THECLA_CONFIG`. [Profiles and provider settings](docs/configuration.md)

## Documentation

- [Inference setup and alternative servers](docs/model-setup.md)
- [Pipeline profiles, configuration, and checks](docs/configuration.md)
- [Benchmarking](docs/benchmarking.md)
- [Research harness and agent workflow](docs/experiments.md)
- [Research and local experiment results](RESEARCH.md)
