# Configure Thecla

The API defaults to `configs/single.toml`. Set `THECLA_CONFIG=configs/rolling.toml` when starting Uvicorn to switch profiles. The benchmark loads multiple profiles in one run.

| Profile | Prefix | Generation |
| --- | --- | --- |
| [Single](../configs/single.toml) | Brief formatted as a manuscript assignment | One completion |
| [Rolling](../configs/rolling.toml) | Same manuscript prefix | Up to three completions at the supplied budget |
| [Raw](../configs/raw.toml) | Brief as entered | One completion |
| [Few-shot](../configs/few-shot.toml) | Two sample manuscripts and the same assignment format | One completion |

## Provider

The default deployment serves vLLM on port 8080 with the alias `local-base`. llama.cpp can expose the same URL and alias. Profiles use the same OpenAI-compatible completion adapter for either engine. [Inference setup](model-setup.md)

Set `provider.base_url`, `provider.model`, and optionally `provider.revision` and `provider.api_key_env`. The revision records which checkpoint you served. Set the environment variable named by `api_key_env` for authenticated endpoints. The completion adapter POSTs to `/v1/completions` relative to the host when the base URL ends in `/v1`. [vLLM completion server documentation](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)

For an instruction-tuned chat baseline, use `provider.mode = "chat"`, a single-call stage list, and `prompt.template = "$brief"`. That adapter uses the OpenAI chat schema. Set `provider.stream_usage = false` for endpoints that reject a streaming usage request. The shipped profiles set a seed. Omit `seed` from a profile to use provider defaults.

## Prompt templates

The prompt template accepts `$brief`, `$example`, and `$opening`. The latter two are profile settings. A sample can establish a format and an opening can establish the next-text pattern. The response contains model-generated text only. Use `$$` for a literal dollar sign in the template.

## Sampling

Set `sampling.max_tokens`, `chunk_tokens`, `temperature`, `top_p`, `seed`, and optionally `stop`. Rolling continues only when the preceding call reports a length limit and emitted text. It keeps the compiled prefix and the most recent `tail_chars` of draft that fit under `max_prompt_bytes`. The byte limit bounds requests in the app. Set the provider's context window to fit the tokenized prompt plus the per-call generation budget.

Rolling derives call seeds from the starting seed and call index. Its request sequence is deterministic for a fixed configuration and sequence of provider responses. Record the model checkpoint, quantization, serving build, hardware, and cache settings when comparing runs. Provider execution and sampling can vary across those conditions.

## Pipeline order

Stages start with `compile, generate`, followed by optional `continue`. Put `evaluate` before or after `assemble` to evaluate the raw or assembled draft, or omit evaluation. The built-in evaluator counts words. Assembly can preserve the exact emitted text or strip outer whitespace. Interchange the five typed callables by constructing a pipeline or using `dataclasses.replace` on `build_pipeline(...)`. Custom compilers and evaluators can await external work. [Pipeline interface](../thecla/pipeline.py)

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
