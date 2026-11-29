# Thecla

A local writing app implementing the generation loop from [HALO](https://arxiv.org/html/2609.31876v1#S3). A frontier model prepares native text prefixes, samples continuations from a base model, and submits a draft with exact references to selected spans. The Python backend resolves the references and streams the resulting draft, sample trace, and token provenance to the React UI. Output is AI-generated; the copy rate measures provenance, not authorship or detector results.

## Run locally

Requires [uv](https://docs.astral.sh/uv/), Python 3.12+, Node.js 22.12+ (or 24), and a recent [Codex CLI](https://developers.openai.com/codex/cli/) (`0.172.0` was used here) for ChatGPT sign-in. vLLM runs separately from the app.

### 1. Serve a base model


```sh
bash scripts/serve-vllm.sh
```

```sh
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python \
  vllm==0.32.0 vllm-gguf-plugin==0.0.5 --torch-backend=cu130

mkdir -p .models
curl --fail --location \
  https://huggingface.co/mradermacher/Qwen3-8B-Base-GGUF/resolve/11c0eaa7581c2cedab123814f676ff44da1bc7b0/Qwen3-8B-Base.Q4_K_M.gguf \
  -o .models/qwen3-8b-base.Q4_K_M.gguf

tokenizer=.models/qwen3-8b-base-tokenizer
mkdir -p "$tokenizer"
for file in config.json tokenizer.json tokenizer_config.json generation_config.json; do
  curl --fail --location \
    "https://huggingface.co/Qwen/Qwen3-8B-Base/resolve/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/$file" \
    -o "$tokenizer/$file" || break
done

bash scripts/serve-vllm.sh
```



```sh
.venv-vllm/bin/vllm serve Qwen/Qwen3-8B-Base --host 127.0.0.1 --port 8001
```

Any served base checkpoint with a compatible `/v1/completions` endpoint can replace Qwen.

### 2. Start the app

```sh
uv sync --python 3.12
npm --prefix frontend ci
npm --prefix frontend run build
uv run uvicorn thecla.server:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. For frontend development, run `npm --prefix frontend run dev` alongside the backend and open <http://127.0.0.1:5173>. Keep both servers on loopback; this is a single-user app, not a hosted service.

### 3. Sign in with ChatGPT

Select **Sign in with ChatGPT** in the app, open the verification link, and enter the device code. [Enable device code login](https://developers.openai.com/codex/auth/#preferred-device-code-authentication-beta) in your ChatGPT security settings (or ask your workspace admin to enable it). If device codes are unavailable, use the standard Codex browser flow against the same app-specific home:

```sh
CODEX_HOME="$HOME/.local/share/thecla/codex" codex login -c 'cli_auth_credentials_store="file"'
```

Thecla uses the official Codex sign-in and your plan or workspace's Codex allowance. It does not take ChatGPT passwords or web session tokens, or switch to paid API calls when signed out. Use a dedicated `THECLA_CODEX_HOME` and treat it as sensitive. To sign out, run `CODEX_HOME="$HOME/.local/share/thecla/codex" codex logout` and restart Thecla. Your brief, optional source material, and base-model samples are sent to the configured frontier provider. The app does not store drafts.

## Configuration

Set environment variables before starting the backend.

| Variable | Default / purpose |
| --- | --- |
| `THECLA_BASE_URL` | `http://127.0.0.1:8001/v1` |
| `THECLA_BASE_MODEL` | `Qwen/Qwen3-8B-Base`; must match the served model name |
| `THECLA_BASE_API_KEY` | Optional bearer key for the base server |
| `THECLA_FRONTIER_PROVIDER` | `codex`; set `openai-compatible` to use a chat-completions endpoint with JSON Schema output |
| `THECLA_FRONTIER_MODEL` | Codex default if unset; required for `openai-compatible` |
| `THECLA_FRONTIER_URL` | `https://api.openai.com/v1`; only used for `openai-compatible` |
| `THECLA_FRONTIER_API_KEY` | Bearer key for `openai-compatible`; separate from ChatGPT sign-in |
| `THECLA_CODEX_BIN` | `codex` |
| `THECLA_CODEX_HOME` | `~/.local/share/thecla/codex` |

The application core uses independent `BaseProvider` and `FrontierProvider` protocols. It assembles drafts in memory, accounts for UTF-8 byte overlap on the tokenization of the final document (`o200k_base`), and reports the achieved copy rate. Set the copy target to 0% for a frontier-only draft. A positive target requires copied passages. A draft that reaches the target using supplied text can skip local sampling. If a sampled draft falls short, the app asks for a revision and shows any remaining shortfall alongside the result. Each prefix can be sampled twice per run. Once the app has samples, it asks for a candidate after every two sampling calls and stops after repeated decisions that make no progress. The first tokenization may download the public tokenizer vocabulary. This app implements HALO generation, not the paper's benchmark harness or detector and watermark experiments.

## Checks

```sh
uv run ruff check thecla tests
uv run ty check thecla tests
uv run pytest -q tests/test_halo.py tests/test_providers.py tests/test_server.py
npm --prefix frontend run typecheck
npm --prefix frontend run build
```
