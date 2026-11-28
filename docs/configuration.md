# Configure Thecla

The API defaults to `configs/prose.toml`. Set `THECLA_CONFIG=configs/rolling.toml` when starting Uvicorn to switch profiles. The benchmark loads multiple profiles in one run.

| Profile | Prefix | Generation |
| --- | --- | --- |
| [Prose](../configs/prose.toml) | Prompt as entered | One chat completion |
| [Local long context](../configs/local-long.toml) | Optional source followed by the assignment | One chat completion with a measured context limit |
| [Single](../configs/single.toml) | Brief formatted as a manuscript assignment | One completion |
| [Rolling](../configs/rolling.toml) | Same manuscript prefix | Up to three completions at the supplied budget |
| [Raw](../configs/raw.toml) | Brief as entered | One completion |
| [Few-shot](../configs/few-shot.toml) | Two sample manuscripts and the same assignment format | One completion |

## Provider

The default deployment serves a chat-capable model on port 8080 with the alias `local-instruct`. Native completion profiles default to `local-base`. llama.cpp and vLLM can expose the same URL and alias. [Inference setup](model-setup.md)

Set `provider.base_url`, `provider.model`, and optionally `provider.revision` and `provider.api_key_env`. The revision records which checkpoint you served. Set the environment variable named by `api_key_env` for authenticated endpoints. The completion adapter POSTs to `/v1/completions` relative to the host when the base URL ends in `/v1`. [vLLM completion server documentation](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)

For free and low-cost hosted execution recipes, immutable large-checkpoint profiles, and
the Kaggle dual-T4 experiment notebook, see [remote inference](remote-inference.md).

For an instruction-tuned chat baseline, use `provider.mode = "chat"`, a single-call stage list, and `prompt.template = "$brief"`. That adapter uses the OpenAI chat schema. Set `provider.stream_usage = false` for endpoints that reject a streaming usage request. The shipped profiles set a seed. Omit `seed` from a profile to use provider defaults.

## Prompt templates

The prompt template accepts `$brief`, `$example`, and `$opening`. The latter two are profile settings. A sample can establish a format and an opening can establish the next-text pattern. Use `$$` for a literal dollar sign in the template. A chat writer can also set `prompt.system`. The adapter passes this text in the system message and counts it toward the context budget when a tokenizer is configured.

The streaming `POST /api/generate` endpoint accepts an assignment as `prompt`. Pass `source`
separately to keep the document distinct from the instruction. The optional `task` selects a
compact, versioned prompt for `compose`, `continue`, `rewrite`, `naturalize`, `copyedit`,
or `adapt`. Specify the reader, purpose, style, and nonnegotiable facts in the assignment.
Requests with only `prompt` still use the configured template directly.
[Task prompts](../thecla/document.py)

For a locked edit, supply `target` as an exact excerpt that occurs once in `source`. A
successful revision emits one `replace` event with the whole result. It preserves whitespace
at the edge of the target and all bytes outside it. Revisions that hit the output limit or lose
the inference stream emit an error without applying the incomplete replacement.

## Sampling

Set `sampling.max_tokens`, `chunk_tokens`, `temperature`, `top_p`, `seed`, and optionally `stop`. Rolling continues only when the preceding call reports a length limit and emitted text. It keeps the compiled prefix and recent draft text within the configured context limits. See [context windows](#context-windows).

Rolling derives call seeds from the starting seed and call index. Its request sequence is deterministic for a fixed configuration and sequence of provider responses. Record the model checkpoint, quantization, serving build, hardware, and cache settings when comparing runs. Provider execution and sampling can vary across those conditions.

## Pipeline order

Stages start with `compile, generate`, followed by optional `continue`. Put `evaluate` before or after `assemble` to evaluate the raw or assembled draft, or omit evaluation. The default evaluator counts words. Local assembly preserves the exact emitted text or strips outer whitespace. [Pipeline interface](../thecla/pipeline.py)

## Development

Start the Python app as described in the [quick start](../README.md). Then run `npm --prefix frontend run dev` in another terminal and open the Vite URL. Vite forwards API requests to the Python server. The frontend uses a pinned preview build of Effect UI. [Effect UI documentation](https://github.com/Effect-TS/ui#quick-start)

Run the checks from the project directory:

```sh
uv run ruff check
uv run ruff format --check
uv run ty check
uv run pytest
npm --prefix frontend run build
```

## Independently configured stages

`[provider]` supplies the first writer call. `[continuation_provider]` can specify a separate native-completion provider for subsequent calls, including a distinct tokenizer and context window. If omitted, continuation uses the main provider. It shares the writer's total sampling budget.

The template remains the default compiler. Add `[compiler.provider]` with `mode = "chat"` to compile with an instruction model. It returns a validated document form, requirements, outline and short opening. The writer prefix retains the complete original brief. The opening is streamed as part of the AI-generated draft. See the [intelligent benchmark profile](../configs/long-form/intelligent.toml).

Optional `[assembler.provider]` and `[evaluator.provider]` sections can select independent chat models. Assembly can return an edited full draft. Evaluation reviews the supplied criteria (or the overall brief) and returns a quality score and per-criterion judgments with passages from the draft. Use `[compiler.sampling]`, `[assembler.sampling]`, or `[evaluator.sampling]` for their independent sampling limits. Instruction stages default to JSON object mode. Set `json_mode = "schema"` when the provider supports constrained JSON schemas or `json_mode = false` for plain chat. Thecla validates the response in each mode. By default, assembly is local and evaluation counts words.

An instruction assembler can set the top-level `assembler_system` message to test a specific
editorial brief. Its response must contain the full draft under the JSON key `draft`.

Use `open_pipeline` to bind configured providers on the server or CLI. For a programmatic integration, pass a typed generator and optional inference-stage bindings to `build_pipeline`. Its compiler, continuation, assembly and evaluation functions are independently replaceable for custom implementations.

## Context windows

Set `[provider.context]` (or the matching stage's provider context) with `tokenizer_file`, `window_tokens` and `reserved_tokens`. The tokenizer accepts Hugging Face `tokenizer.json` files. File paths can include environment variables. Match the context window to the serving configuration, and reserve space for special tokens and provider-specific chat framing. The code counts message text using the tokenizer and accounts for the framing through that explicit reserve. Match counting against usage on the selected endpoint when changing the chat template.

Thecla reserves the requested output space before each call. An oversized compiled brief fails with a context error. For rolling, the compiler prefix stays intact and Thecla retains as much recent draft as fits under the token, character and byte limits. The complete draft is still emitted. Profiles without a configured tokenizer retain the original byte limit and rely on the provider to enforce its context window.

Use `max_output_tokens` to set a request's output allowance within its profile limit.
`context_mode = "selective"` is available for composition, continuation, and locked edits.
It ranks exact blocks by lexical overlap, includes context near a locked target or story
ending, and sends the selected blocks in source order. The completion event lists the
selected source ranges as zero-based character offsets, with exclusive ends. Full source is
the default. The app reports when it used excerpts, omitted older draft text during rolling,
or reached the output limit. For llama.cpp set `provider.cache_prompt` to enable or disable
slot reuse. When the server reports timings, each call records prefill, cached-token count,
and decoding time.
