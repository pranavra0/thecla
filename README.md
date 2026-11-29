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
| `THECLA_BASE_TOP_P` | `0.95` |
| `THECLA_FRONTIER_TOKEN_BUDGET` | `16384` estimated framing-free frontier input tokens per decision |
| `THECLA_FRONTIER_PROVIDER` | `codex`; set `openai-compatible` to use a chat-completions endpoint with JSON Schema output |
| `THECLA_FRONTIER_MODEL` | Codex default if unset; required for `openai-compatible` |
| `THECLA_FRONTIER_URL` | `https://api.openai.com/v1`; only used for `openai-compatible` |
| `THECLA_FRONTIER_API_KEY` | Bearer key for `openai-compatible`; separate from ChatGPT sign-in |
| `THECLA_CODEX_BIN` | `codex` |
| `THECLA_CODEX_EFFORT` | Model default if unset |
| `THECLA_CODEX_TURN_TIMEOUT` | `180` seconds per generation turn |
| `THECLA_CODEX_HOME` | `~/.local/share/thecla/codex` |

The default strategy presents stable passage IDs to the frontier. It preserves older samples for assembly and prioritizes sources from the latest checked draft and recent alternatives when building the next prompt. The in-memory run state is reconstructed into bounded messages for fresh Codex turns. The input budget uses `o200k_base` as an estimate. Leave headroom for provider instructions, schemas, and generated output when setting it for a smaller model.

The copy rate counts final-document tokens that overlap at least one copied byte. The Provenance panel also shows per-source token shares weighted by overlap, exact copied bytes, boundary-straddling tokens, and sample utilization. Supplied text carries user-source attribution regardless of authorship. Set the copy target to 0% for frontier-only writing. The registry aims for a positive target using relevant passages. If the sampling budget runs out, it can return an original draft with the achieved rate. The brief guides generation and is excluded from the default copy pool. An API caller can opt in with `copy_from_brief`.

The API and evaluation CLI support `registry`, `legacy`, and `paper`, plus three opt-in workflows. `planned` prepares and reviews a full frontier draft. `staged` drafts units in order, with local continuations conditioned on the preceding prose and relevant source notes. `selective` adds a separate passage-selection decision before each unit. The result reports why a positive-copy-target run fell back to frontier-only text. The API accepts `base_token_budget` to cap total reserved local output tokens. The first tokenization may download the public tokenizer vocabulary.

The GGUF launcher defaults to a 2,048-token context and a 384 MiB KV cache with prefix caching. Override `THECLA_VLLM_CONTEXT_TOKENS`, `THECLA_VLLM_MAX_SEQS`, `THECLA_VLLM_BATCH_TOKENS`, `THECLA_VLLM_KV_CACHE_BYTES`, or `THECLA_VLLM_GPU_UTILIZATION` when tuning the deployment. Set `THECLA_VLLM_PREFIX_CACHE=0` for a cache ablation.

See the [technical audit](docs/AUDIT.md), [generation evaluation guide](docs/EVALUATION.md), and [offline detector evaluation guide](docs/DETECTORS.md), and [local experiment results](docs/EXPERIMENTS.md).

## Checks

```sh
uv run ruff check thecla tests evaluation
uv run ty check thecla tests evaluation
uv run pytest -q
npm --prefix frontend run typecheck
npm --prefix frontend run build
```
