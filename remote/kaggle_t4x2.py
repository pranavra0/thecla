"""Run the preregistered Qwen3-14B Base vs Qwen3-8B screen on Kaggle's dual T4."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from thecla.config import load_config  # noqa: E402
from thecla.experiment import generate, preregister  # noqa: E402


def wait_for_server(port: int, model: str, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 900
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited early for {model} (status {process.returncode}).")
        try:
            with urlopen(url, timeout=3) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, OSError):
            time.sleep(5)
    raise TimeoutError(f"vLLM did not become ready for {model} within 15 minutes.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-s", type=float, default=2)
    parser.add_argument("--acknowledge-kaggle-quota", action="store_true")
    args = parser.parse_args()
    if not args.acknowledge_kaggle_quota:
        parser.error("Review your Kaggle GPU quota, then pass --acknowledge-kaggle-quota.")

    import torch

    if torch.cuda.device_count() != 2:
        parser.error(f"Expected 2 visible GPUs; found {torch.cuda.device_count()}.")

    args.out = args.out.resolve()
    proposal = ROOT / "configs/research/remote/qwen3-14b-kaggle.proposal.toml"
    candidate_cfg = ROOT / "configs/research/remote/qwen3-14b-base-kaggle.toml"
    baseline_cfg = ROOT / "configs/research/remote/qwen3-8b-instruct-kaggle.toml"
    quantization = "bitsandbytes 4-bit"
    preregister(
        proposal,
        args.out,
        f"Kaggle dual Tesla T4; vLLM 0.21.0; {quantization}; 8,192 context",
        None,
        None,
        args.pause_s,
    )

    processes = []
    server_ready_s = {}
    generation_started = None
    model_cache = Path("/kaggle/temp/hf-cache")
    model_cache.mkdir(parents=True, exist_ok=True)
    try:
        for device, port, model, revision in (
            (
                "0",
                8000,
                "Qwen/Qwen3-14B-Base",
                "0b0bd3732e2c374d483664439ea334928b65f304",
            ),
            (
                "1",
                8001,
                "Qwen/Qwen3-8B",
                "b968826d9c46dd6066d109eabc6255188de91218",
            ),
        ):
            environment = os.environ | {
                "CUDA_VISIBLE_DEVICES": device,
                "HF_HOME": str(model_cache),
                "HF_HUB_DISABLE_TELEMETRY": "1",
            }
            command = [
                sys.executable,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                model,
                "--revision",
                revision,
                "--served-model-name",
                model,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--max-model-len",
                "8192",
                "--max-num-seqs",
                "1",
                "--gpu-memory-utilization",
                "0.92",
                "--quantization",
                "bitsandbytes",
            ]
            started = time.perf_counter()
            process = subprocess.Popen(command, cwd=ROOT, env=environment)
            processes.append(process)
            wait_for_server(port, model, process)
            server_ready_s[model] = round(time.perf_counter() - started, 3)

        configs = [load_config(baseline_cfg), load_config(candidate_cfg)]
        # Fail before generation if server aliases differ from the experiment config.
        for config in configs:
            if not config.provider.base_url:
                raise ValueError(f"Missing endpoint in {config.name}.")
        generation_started = time.perf_counter()
        asyncio.run(generate(args.out))
        runtime = {
            "gpu": "2 x NVIDIA Tesla T4",
            "quantization": quantization,
            "vllm_version": "0.21.0",
            "model_server_ready_s": server_ready_s,
            "generation_wall_s": round(time.perf_counter() - generation_started, 3),
            "compute_cash_usd": 0,
            "compute_cash_note": "Kaggle included notebook quota; GPU time is consumed.",
        }
        runtime_path = args.out / "runtime.json"
        runtime_path.write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
        generation_manifest = json.loads((args.out / "generation.json").read_text("utf-8"))
        generation_manifest["runtime.json"] = sha256(runtime_path.read_bytes()).hexdigest()
        (args.out / "generation.json").write_text(
            json.dumps(generation_manifest, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
