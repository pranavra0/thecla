"""Optional Modal host for Thecla's existing OpenAI-compatible provider adapter.

Deploy only after setting THECLA_MODAL_BILLING_ACK explicitly. GPU time, storage,
and outbound model downloads may exceed included credits.
"""

import os

if (
    not os.environ.get("MODAL_TASK_ID")
    and os.environ.get("THECLA_MODAL_BILLING_ACK") != "I_ACCEPT_POSSIBLE_CHARGES"
):
    raise SystemExit(
        "Set THECLA_MODAL_BILLING_ACK=I_ACCEPT_POSSIBLE_CHARGES only after reviewing "
        "your Modal credits and billing settings."
    )

import modal

MODEL_ID = os.environ.get("THECLA_MODEL_ID", "Qwen/Qwen3-14B-Base")
MODEL_REVISION = os.environ.get(
    "THECLA_MODEL_REVISION", "0b0bd3732e2c374d483664439ea334928b65f304"
)
GPU = os.environ.get("THECLA_MODAL_GPU", "A100-80GB")
PORT = 8000

app = modal.App("thecla-openai-compatible")
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0")
    .env({"THECLA_MODAL_BILLING_ACK": "I_ACCEPT_POSSIBLE_CHARGES"})
)
model_cache = modal.Volume.from_name("thecla-model-cache", create_if_missing=True)


@app.server(
    image=image,
    gpu=GPU,
    scaledown_window=60,
    startup_timeout=20 * 60,
    volumes={"/root/.cache/huggingface": model_cache},
    secrets=[modal.Secret.from_name("thecla-vllm-auth")],
    port=PORT,
    # The vLLM server below enforces its own bearer key.
    unauthenticated=True,
)
class VLLMServer:
    @modal.enter()
    def start(self):
        import subprocess

        command = [
            "vllm",
            "serve",
            MODEL_ID,
            "--revision",
            MODEL_REVISION,
            "--served-model-name",
            MODEL_ID,
            "--host",
            "0.0.0.0",
            "--port",
            str(PORT),
            "--api-key",
            os.environ["THECLA_REMOTE_API_KEY"],
            "--max-model-len",
            os.environ.get("THECLA_MAX_MODEL_LEN", "8192"),
            "--gpu-memory-utilization",
            os.environ.get("THECLA_GPU_MEMORY_UTILIZATION", "0.88"),
        ]
        self.process = subprocess.Popen(command)

    @modal.exit()
    def stop(self):
        self.process.terminate()
