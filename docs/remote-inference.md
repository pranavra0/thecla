# Remote inference

Thecla already accepts any OpenAI-compatible completion or chat endpoint through
`Provider.base_url`; there is no provider-specific runtime path. Remote services use
the same streaming adapter, stage metrics, and experiment archive as local llama.cpp
or vLLM. Set `provider.api_key_env` to the name of an environment variable when the
endpoint requires a bearer token. Do not put credentials in TOML or benchmark artifacts.

## Candidate checkpoints

Pinned initial candidates are native completion models so their base-model behavior is
measured directly, without adding an instruction-tuning or chat-template change.

| Candidate | Immutable revision | Profile | Proposal |
| --- | --- | --- | --- |
| Qwen3-14B-Base | `0b0bd3732e2c374d483664439ea334928b65f304` | [profile](../configs/research/remote/qwen3-14b-base.toml) | [proposal](../configs/research/remote/qwen3-14b-base.proposal.toml) |
| OLMo-2-0325-32B | `cc9d3cf9c7230b86ee6b84607b37db1c01e3f1ed` | [profile](../configs/research/remote/olmo2-32b-base.toml) | [proposal](../configs/research/remote/olmo2-32b-base.proposal.toml) |
| Olmo-3-1125-32B | `c2b61dae89a1ad10e4ad5653d0e46b590902607b` | [profile](../configs/research/remote/olmo3-32b-base.toml) | [proposal](../configs/research/remote/olmo3-32b-base.proposal.toml) |
| Gemma 4 31B Instruct (free hosted) | API free variant released 2026-04-02 | [profile](../configs/research/remote/gemma4-31b-free.toml) | [proposal](../configs/research/remote/gemma4-31b-free.proposal.toml) |

All three compare with the existing Qwen3-8B instruct direct profile, at the same
development briefs, seed, 2,300-token generation ceiling, temperature, and top-p.
The direct user brief is retained as the completion prompt. Model-family prompting,
quantization, serving build, and GPU must be recorded because they can change both prose
and speed. The 32B candidates are base checkpoints; an instruct-tuned model would be a
separate experiment, not a silent substitute.

Prepare a run for a selected checkpoint after its endpoint is reachable:

```sh
uv run python -m thecla.experiment prepare \
  configs/research/remote/qwen3-14b-base.proposal.toml \
  --out benchmark-runs/remote/qwen3-14b-development \
  --serving 'provider / hardware / quantization / version' \
  --pause-s 2
```

For the two 32B checkpoints, replace the proposal and output path. Review `plan.json`
and `preregistered.json` before generation, then run `uv run python -m
thecla.experiment generate benchmark-runs/remote/qwen3-14b-development`. The remote
profile defaults to localhost port 8000 for a self-hosted vLLM server. For hosted APIs,
edit `base_url` and `api_key_env` in the profile before preparing the experiment. Keep
the API key in the named environment variable. `generate` verifies the frozen source,
config, dataset, tokenizer assets, and provider revisions before making calls.

The development set is for screening only. After a candidate survives development,
use `confirm` with the archived development run and the disjoint holdout dataset; retain
only after a passing holdout with independent human review. The experiment report includes
actual prose pairs, deterministic instruction checks, criterion-level human judgments,
latency, token use, and cost when the provider supplies token usage and declared rates.
Do not use the writing model as its own judge. For an independent writing evaluation,
use `thecla.experiment judge` with a separately configured reviewer and inspect its
evidence; model judgments are development feedback, not holdout approval.

## Kaggle dual-T4 notebooks

Kaggle offers GPU notebook sessions, including a dual-T4 option in eligible accounts.
Availability, GPU type, and quota vary by account and can change; check the notebook
accelerator selector and quota display before a run. Use a private notebook and private
input dataset for unpublished briefs. Do not publish outputs, checkpoints, or prompts
as a public Kaggle dataset. Kaggle kernels are ephemeral, so download the completed
experiment directory from notebook output before ending the session.

The repository includes an executable [Kaggle notebook](../remote/kaggle-qwen3-14b-t4x2.ipynb)
and its pinned [runner](../remote/kaggle_t4x2.py) for the Qwen3-14B-Base comparison.
It runs Qwen3-14B-Base and the Qwen3-8B instruct incumbent concurrently, one quantized
model per T4, and calls Thecla's existing paired experiment path. Review the live quota
and pass the explicit `--acknowledge-kaggle-quota` flag in the notebook runner. To set it
up, create a **private** Kaggle dataset with slug `thecla-source`. You can upload a ZIP
bundle named `thecla-source.zip` as a dataset file; the notebook extracts it into
`/kaggle/working`. Or include these paths from the repository directly: `thecla/`,
`remote/`, `configs/research/remote/`,
`configs/research/qwen-direct.toml`, `benchmarks/research/prose-v1.toml`,
`benchmarks/research/development-v1.json`, `pyproject.toml`, and `uv.lock`. Do not upload
`.env` files, local `benchmark-runs/`, model caches, or credentials. Import this notebook
into Kaggle, attach the private dataset, turn on Internet, select **T4 x2**, check the
remaining GPU quota, and run the cells from top to bottom. It makes 28 generation calls
(14 briefs x 2 models) on the development set. Download the resulting
`qwen3-14b-development` directory from notebook output.

Use a
quantization that fits the selected GPU pair and record the exact format and settings. A 32B full
precision checkpoint will not fit across 2 x 16 GB T4 memory; use an appropriate
quantized checkpoint or a quantized load supported by the serving stack. Validate the
server's `/v1/models` and a one-prompt completion before spending the session quota.
The included credit/quota is not a reason to bypass Kaggle rate or acceptable-use rules.

The notebook records server-ready times separately from per-request latency, and writes
an integrity-hashed runtime sidecar with GPU, quantization, startup, generation time, and
cash cost. Kaggle's cash cost is zero under included quota; GPU minutes still consume the
account allowance. To extend the runner to other models, change both vLLM command settings
and matching TOML profiles before preparation. Do not change sampling or briefs in only
one profile.

## Google Colab alternative

Use the [Colab notebook](../remote/colab-qwen3-14b.ipynb) if Kaggle dataset setup is
inconvenient. It uses Colab's upload picker: upload the prepared `thecla-source-colab.zip`
bundle, select a free T4 runtime if available, and run the cells. Colab's free GPU access
and usage limits change dynamically; sessions are not guaranteed and free notebooks have
a 12-hour maximum. Check the runtime type before starting, and save the downloaded result
archive when the notebook finishes. [Colab resource limits](https://research.google.com/colaboratory/faq.html)

This screen runs the 14B candidate on one GPU and reuses the exact 14-case, seed-41
Qwen3-8B baseline saved from the prior development run. The seed, prompts, temperature,
top-p, and output cap match. Quantization and hardware differ (baseline Q4_K_M on the
RTX 3070 Ti; candidate bitsandbytes 4-bit on Colab), so treat speed comparisons as
observed serving results rather than a controlled hardware-only model comparison. It
exports blind pairs and a separate pair key for review. The actual saved Qwen3-8B drafts
and their source plan travel inside the private ZIP bundle.

## Modal

`remote/modal_vllm.py` provides a vLLM OpenAI-compatible endpoint. It requires an
explicit billing acknowledgement in the shell before even importing Modal, and the
server applies a bearer key through vLLM. Modal GPU use requires a payment method. The
current Starter plan lists $30/month in compute credits and the A100 80 GB rate as
$0.000694/second (about $2.50/GPU-hour), before CPU and memory charges. Credits may not
cover a full run, model download, cache storage, or cold start. Check current credits and
billing limits first. Sign in with `uv run --with modal modal setup`, add a payment
method, and set a Modal secret named `thecla-vllm-auth` containing `THECLA_REMOTE_API_KEY`
(and `HF_TOKEN` only for gated weights). You can create it through the dashboard or with
`modal secret create thecla-vllm-auth --from-dotenv .modal.env`; remove the local secret
file afterwards and keep it out of version control. These public checkpoints do not need
an HF token. Then choose the immutable model and revision:

```sh
export THECLA_MODAL_BILLING_ACK=I_ACCEPT_POSSIBLE_CHARGES
export THECLA_MODEL_ID=Qwen/Qwen3-14B-Base
export THECLA_MODEL_REVISION=0b0bd3732e2c374d483664439ea334928b65f304
export THECLA_MODAL_GPU=A100-80GB
uv run --with modal modal deploy remote/modal_vllm.py
```

`modal deploy` creates the endpoint; each live request can start paid GPU compute. The
one-minute scale-down window reduces idle time but does not cap spend. Stop/delete the
app and check usage after each experiment. For 32B models, GPU capacity and memory
settings may need adjustment. Set `THECLA_MAX_MODEL_LEN=4096` for OLMo-2-0325-32B, whose
native context is 4,096 tokens. Record cold-start time separately from per-request latency.

After generation, stop the deployed app and remove the cached checkpoint volume if you
do not plan to reuse it:

```sh
uv run --with modal modal app stop thecla-openai-compatible
uv run --with modal modal volume delete thecla-model-cache
```

Stopping the deployed app is permanent; redeploy it when needed again. Volume deletion
is irreversible and removes the cached model. Check Modal billing usage before and after
the run.

Set the remote profile's `base_url` to the deployed URL ending in `/v1`,
`api_key_env = "THECLA_REMOTE_API_KEY"`, and export that key locally. Keep access
restricted to the bearer key; do not share an unauthenticated endpoint.

## Free hosted APIs for planning and independent review

OpenRouter currently offers free, OpenAI-compatible chat model variants at
`https://openrouter.ai/api/v1`. The free variants require an API key, are rate limited
(currently up to 20 requests per minute and 50 per day), and carry no token charge.
Create an OpenRouter account and API key, but do not buy credits; free model variants
ending in `:free` do not require a credit purchase. Set `OPENROUTER_API_KEY` in the local
environment before using the included judge profile.
Use a fixed free model ID, not `openrouter/free`, for a reproducible reviewer: the router
can choose a different model on different calls. A sample independent judge profile is
provided in [openrouter-free-judge.toml](../configs/research/remote/openrouter-free-judge.toml).
Keep the account unfunded and never switch that profile to a paid model. Free service
availability, rate limits, privacy terms, and the underlying model can change; inspect
the provider/model terms before sending research text. The currently selected Gemma 4
31B free endpoint is capable of JSON output and is suitable as an independent *development*
reviewer; its serving weights can still change behind the API alias. Its release label is
recorded in the config but is not a cryptographic checkpoint hash. Do not use any API
judge as a substitute for human holdout review. Free NVIDIA Nemotron endpoints specifically
disclose collection and improvement use, so do not send confidential or personal data to
those variants.

Hugging Face's current Inference Providers pricing lists no included credits for free
accounts. Inference requires purchased credits or a paid PRO/Team/Enterprise plan, so it
is not a zero-cost route unless the user has explicitly authorized use of existing paid
credits. Its OpenAI-compatible router is `https://router.huggingface.co/v1`; a fine-grained
HF token with inference-provider permission is required. Do not use a credential that
can draw on purchased credits for this work unless that spend is separately authorized.

Hugging Face ZeroGPU gives free accounts five GPU minutes per day and is currently only
compatible with Gradio Spaces. It is a poor fit for loading a 14B/32B checkpoint and
running matched writing suites: the daily quota is short, and cold starts consume it.
Treat it as a possible smoke-check service, not a route for the planned empirical runs.
Kaggle is the best free-GPU route for the larger open checkpoints; Modal is the flexible
low-cost burst route when the user accepts the possible spend. The existing inference
abstraction stays unchanged.

## Authorship and data handling

Every generated trial remains labeled `ai` and records the served model alias, immutable
revision, config, request seed, and metrics. Provider labels or detector scores never
change that provenance. Keep the full disclosed drafts and prompts in private experiment
artifacts and avoid uploading unpublished research text to a third-party endpoint unless
that service's data terms are acceptable for the material.

## Sources

- [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks) and [GPU quota tips](https://www.kaggle.com/page/GPU-tips-and-tricks)
- [Modal pricing](https://modal.com/pricing), [GPU guide](https://modal.com/docs/guide/gpu), and [OpenAI-compatible vLLM example](https://modal.com/docs/examples/llm_inference)
- [Hugging Face Inference Providers pricing](https://huggingface.co/docs/inference-providers/pricing) and [ZeroGPU quotas](https://huggingface.co/docs/hub/main/spaces-zerogpu)
- [OpenRouter free models and request limits](https://openrouter.ai/collections/free-models/) and [OpenRouter free model API](https://openrouter.ai/openrouter/free)
- [Qwen3-14B-Base](https://huggingface.co/Qwen/Qwen3-14B-Base), [OLMo-2-0325-32B](https://huggingface.co/allenai/OLMo-2-0325-32B), and [Olmo-3-1125-32B](https://huggingface.co/allenai/Olmo-3-1125-32B)
