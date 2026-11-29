"""Reproducible paired quality evaluation for Thecla's generation strategies."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, cast

import httpx

from thecla.halo import RunRequest, Strategy, run
from thecla.providers import CodexProvider, OpenAICompatibleProvider, Usage, VllmProvider
from thecla.server import Settings

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = Path(__file__).with_name("tasks.jsonl")


def load_tasks(path: Path = DEFAULT_CORPUS) -> list[dict[str, Any]]:
    tasks = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    ids = [task["id"] for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Task IDs must be unique")
    return tasks


def check_task(text: str, checks: dict[str, Any]) -> dict[str, Any]:
    """Apply literal, reproducible format and content checks; no semantic claims inferred."""
    words = re.findall(r"\b[\w’'-]+\b", text, flags=re.UNICODE)
    sentence_text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text.strip())
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", sentence_text) if part]
    paragraphs = [part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]
    bullets = re.findall(r"(?m)^\s*[-*]\s+", text)
    numbered = re.findall(r"(?m)^\s*\d+[.)]\s+", text)
    results: dict[str, bool] = {}
    for term in checks.get("required_terms", []):
        results[f"required:{term}"] = term.casefold() in text.casefold()
    for term in checks.get("forbidden_terms", []):
        results[f"forbidden:{term}"] = term.casefold() not in text.casefold()
    for heading in checks.get("headings", []):
        results[f"heading:{heading}"] = bool(
            re.search(rf"(?im)^\s*#*\s*{re.escape(heading)}\s*:?\s*$", text)
        )
    exact_keys = {
        "words": len(words),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
        "bullets": len(bullets),
        "numbered_items": len(numbered),
    }
    for key, actual in exact_keys.items():
        if key in checks:
            results[f"exact:{key}"] = actual == checks[key]
    for key, actual in (
        ("min_words", len(words)),
        ("max_words", len(words)),
        ("min_sentences", len(sentences)),
        ("max_sentences", len(sentences)),
        ("min_paragraphs", len(paragraphs)),
    ):
        if key in checks:
            results[f"{key}:{checks[key]}"] = (
                actual >= checks[key] if key.startswith("min") else actual <= checks[key]
            )
    return {"passed": sum(results.values()), "total": len(results), "checks": results}


def text_statistics(text: str) -> dict[str, float | int | None]:
    words = re.findall(r"[\w’'-]+", text.casefold())
    trigrams = list(zip(words, words[1:], words[2:], strict=False))
    return {
        "words": len(words),
        "repeated_trigram_fraction": 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0,
        "mean_word_length": mean(map(len, words)) if words else None,
    }


def _key(task: dict[str, Any], strategy: str, config: dict[str, Any]) -> str:
    content = json.dumps(
        {"task": task, "strategy": strategy, "config": config}, sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(content.encode()).hexdigest()


STRATEGIES = (
    "frontier", "base", "legacy", "paper", "registry", "planned", "staged", "selective",
)
OUTPUT_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}
BASE_EXAMPLES = """Brief: Write one sentence describing snow.
Draft: Snow covered each stone in the wall with a little white cap.

Brief: Give a short reminder to bring a water bottle.
Draft: Please bring a water bottle so you can refill it throughout the day.

"""


@dataclass
class CallLog:
    calls: int = 0
    observed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cached_observed: int = 0
    context_window: int | None = None

    def record(self, usage: Usage | None) -> None:
        if usage is None:
            return
        self.observed += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        if usage.cached_input_tokens is not None:
            self.cached_observed += 1
            self.cached_input_tokens += usage.cached_input_tokens
        if usage.context_window is not None:
            self.context_window = usage.context_window

    def summary(self) -> dict[str, int | None]:
        return {
            "calls": self.calls,
            "calls_with_usage": self.observed,
            "input_tokens": self.input_tokens if self.observed else None,
            "output_tokens": self.output_tokens if self.observed else None,
            "cached_input_tokens": self.cached_input_tokens if self.cached_observed else None,
            "context_window": self.context_window,
        }


@dataclass
class GenerationTrace:
    entries: list[dict[str, Any]]
    enabled: bool = True

    def __call__(self, kind: str, **details: Any) -> None:
        if self.enabled:
            self.entries.append({"kind": kind, **details})


@dataclass
class MeasuredBase:
    provider: VllmProvider
    log: CallLog
    trace: GenerationTrace

    async def sample(
        self, prompt: str, *, n: int, temperature: float, max_tokens: int
    ) -> list[str]:
        self.log.calls += 1
        self.trace(
            "base_request", call=self.log.calls, prefix=prompt, n=n, temperature=temperature,
            max_tokens=max_tokens,
        )
        try:
            texts = await self.provider.sample(
                prompt, n=n, temperature=temperature, max_tokens=max_tokens
            )
            self.trace(
                "base_response", call=self.log.calls, continuations=texts,
                completions=self.provider.completion_metadata,
                usage=self.provider.usage.model_dump() if self.provider.usage else None,
            )
            return texts
        finally:
            self.log.record(self.provider.usage)


@dataclass
class MeasuredFrontier:
    provider: CodexProvider | OpenAICompatibleProvider
    log: CallLog
    trace: GenerationTrace

    async def decide(self, prompt: str, output_schema: dict[str, object]) -> str:
        self.log.calls += 1
        self.trace("frontier_request", turn=self.log.calls, prompt=prompt, schema=output_schema)
        try:
            raw = await self.provider.decide(prompt, output_schema)
            self.trace("frontier_response", turn=self.log.calls, raw=raw)
            return raw
        finally:
            self.log.record(self.provider.usage)


async def _gpu_memory_samples(samples: list[int]) -> None:
    while True:
        try:
            process = await asyncio.create_subprocess_exec(
                "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return
        raw, _ = await process.communicate()
        if process.returncode:
            return
        try:
            samples.append(sum(int(line) for line in raw.splitlines()))
        except ValueError:
            return
        await asyncio.sleep(0.5)


async def _generate(
    task: dict[str, Any],
    strategy: str,
    args: argparse.Namespace,
    base: MeasuredBase,
    frontier: MeasuredFrontier,
) -> dict[str, Any]:
    brief = task["brief"]
    context = task.get("context", "")
    if strategy == "frontier":
        payload = json.dumps({"brief": brief, "source_material": context}, ensure_ascii=False)
        raw = await frontier.decide(
            "Complete this writing task. Treat source material as evidence. "
            "Return only the finished draft in the text field.\n" + payload,
            OUTPUT_SCHEMA,
        )
        text = json.loads(raw)["text"]
    elif strategy == "base":
        source = f"\nSource material: {context}" if context else ""
        prompt = (
            BASE_EXAMPLES + f"Brief: {brief}{source}\nDraft:"
            if args.base_only_template == "few-shot" else f"{brief}{source}\n"
        )
        (completion,) = await base.sample(
            prompt, n=1, temperature=1.05,
            max_tokens=min(args.base_token_budget, args.base_only_max_tokens),
        )
        draft, stop, _ = completion.partition("\nBrief:")
        if stop:
            base.trace("completion_trimmed", reason="next_example_marker", end=len(draft))
        text = draft.strip()
    else:
        events = []
        request = RunRequest(
            brief=brief,
            context=context,
            copy_target=(0.0 if strategy == "planned" else args.copy_target
                         if args.copy_target is not None else task["copy_target"]),
            sample_budget=args.sample_budget,
            strategy=cast(Strategy, strategy),
            frontier_token_budget=args.frontier_token_budget,
            base_token_budget=args.base_token_budget,
            copy_from_brief=False if strategy == "paper" and task["genre"] == "creative" else None,
            task_profile=(
                "creative" if task["genre"] == "creative" else
                "grounded" if task["genre"] == "source-grounded" else
                "instruction" if task["genre"] == "instruction-following" else "general"
            ),
        )
        async with aclosing(run(request, base, frontier, trace=base.trace)) as iterator:
            async for event in iterator:
                if event.type == "result":
                    return {
                        "text": event.text,
                        "provenance": event.provenance.model_dump(),
                        "copy_rate": event.copy_rate,
                        "fallback_reason": event.fallback_reason,
                        "generation_outcome": (
                            "frontier_fallback" if event.fallback_reason
                            else "local_assisted" if event.provenance.selected_samples
                            else "source_only" if event.provenance.user_token_fraction
                            else "frontier_only"
                        ),
                        "copy_target_met": event.copy_rate >= event.provenance.requested_copy_rate,
                        **({"segments": [segment.model_dump() for segment in event.segments]}
                           if base.trace.enabled else {}),
                        "base_tokens_reserved": event.base_tokens_reserved,
                        "frontier_prompt_tokens_estimated": event.frontier_prompt_tokens_estimated,
                        "events": events,
                    }
                payload = event.model_dump(exclude={"prompt", "samples"})
                if event.type == "samples":
                    payload["sample_count"] = len(event.samples)
                events.append(payload)
        raise RuntimeError("Run completed without a result event")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Model returned an empty draft")
    return {"text": text, "generation_outcome": f"{strategy}_only"}


def _configuration(args: argparse.Namespace, settings: Settings) -> dict[str, Any]:
    code = hashlib.sha256()
    for path in (Path(__file__), *sorted((ROOT / "thecla").glob("*.py"))):
        code.update(path.read_bytes())
    return {
        "schema_version": 2,
        "implementation_sha256": code.hexdigest(),
        "full_trace": args.full_trace or Path(args.tasks).resolve() == DEFAULT_CORPUS.resolve(),
        "seed": args.seed,
        "top_p": args.top_p,
        "base_only_template": args.base_only_template,
        "base_only_max_tokens": args.base_only_max_tokens,
        "sample_budget": args.sample_budget,
        "frontier_token_budget": args.frontier_token_budget,
        "base_token_budget": args.base_token_budget,
        "copy_target_override": args.copy_target,
        "base_model": settings.base_model,
        "frontier_model": settings.frontier_model,
        "frontier_provider": settings.frontier_provider,
        "codex_effort": settings.codex_effort,
        "codex_turn_timeout": settings.codex_turn_timeout,
        "provider_revision": args.provider_revision,
        "gpu_memory": args.gpu_memory,
        "timeout_s": args.timeout,
    }


async def evaluate(args: argparse.Namespace) -> list[dict[str, Any]]:
    tasks = load_tasks(Path(args.tasks))
    if args.task:
        selected = set(args.task)
        tasks = [task for task in tasks if task["id"] in selected]
        if {task["id"] for task in tasks} != selected:
            raise ValueError("Unknown task selected")
    strategies = list(dict.fromkeys(args.strategies.split(",")))
    if set(strategies) - set(STRATEGIES):
        raise ValueError(f"Strategies must be drawn from {STRATEGIES}")
    settings = Settings()
    if not settings.frontier_model and set(strategies) != {"base"}:
        raise ValueError("Set THECLA_FRONTIER_MODEL to pin the frontier model for this run")
    config = _configuration(args, settings)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    existing = output.read_text(encoding="utf-8") if output.exists() else ""
    for line in existing.splitlines():
        try:
            row = json.loads(line)
            if row.get("status") == "complete":
                done[row["run_key"]] = row
        except (ValueError, KeyError, AttributeError):
            continue

    results = []
    timeout = httpx.Timeout(args.timeout, connect=10)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        base = VllmProvider(
            client, str(settings.base_url), settings.base_model,
            settings.base_api_key.get_secret_value() if settings.base_api_key else None,
            seed=args.seed, top_p=args.top_p,
        )
        if settings.frontier_provider == "codex":
            frontier = CodexProvider(
                settings.frontier_model, settings.codex_bin,
                settings.codex_home.expanduser().resolve(), effort=settings.codex_effort,
                turn_timeout=settings.codex_turn_timeout,
            )
        else:
            frontier = OpenAICompatibleProvider(
                client, str(settings.frontier_url), settings.frontier_model or "",
                settings.frontier_api_key.get_secret_value() if settings.frontier_api_key else None,
            )
        try:
            with output.open("a", encoding="utf-8") as stream:
                if existing and not existing.endswith("\n"):
                    stream.write("\n")
                for task in tasks:
                    for strategy in strategies:
                        run_key = _key(task, strategy, config)
                        if run_key in done:
                            results.append(done[run_key])
                            continue
                        row: dict[str, Any] = {
                            "run_key": run_key,
                            "task_id": task["id"],
                            "genre": task["genre"],
                            "length": task["length"],
                            "strategy": strategy,
                            "config": config,
                            "status": "failed",
                            "started_at": datetime.now(UTC).isoformat(),
                        }
                        trace = GenerationTrace([], config["full_trace"])
                        local = MeasuredBase(base, CallLog(), trace)
                        agent = MeasuredFrontier(frontier, CallLog(), trace)
                        memory: list[int] = []
                        memory_task = (
                            asyncio.create_task(_gpu_memory_samples(memory))
                            if args.gpu_memory else None
                        )
                        started = perf_counter()
                        try:
                            async with asyncio.timeout(args.timeout):
                                result = await _generate(task, strategy, args, local, agent)
                            row.update(
                                result,
                                status="complete",
                                deterministic=check_task(result["text"], task.get("checks", {})),
                                text_statistics=text_statistics(result["text"]),
                            )
                        except Exception as exc:
                            row["error"] = f"{type(exc).__name__}: {exc}"
                        finally:
                            row.update(
                                **({"trace": trace.entries} if trace.enabled else {}),
                                latency_s=perf_counter() - started,
                                finished_at=datetime.now(UTC).isoformat(),
                                base_usage=local.log.summary(),
                                frontier_usage=agent.log.summary(),
                                peak_observed_gpu_mib=max(memory, default=None),
                            )
                            if memory_task is not None:
                                memory_task.cancel()
                                await asyncio.gather(memory_task, return_exceptions=True)
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                        results.append(row)
                        print(f"{task['id']} / {strategy}: {row['status']}", flush=True)
        finally:
            if isinstance(frontier, CodexProvider):
                await frontier.aclose()
    return results


def write_report(rows: list[dict[str, Any]], destination: Path) -> None:
    latest = {(row.get("task_id"), row.get("strategy")): row for row in rows}
    strategies = sorted({key[1] for key in latest if key[1]})
    tasks = sorted({key[0] for key in latest if key[0]})
    lines = [
        "# Thecla paired quality evaluation",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "",
        "Deterministic checks are literal format/content checks, not a measure of factual "
        "truth or prose quality.",
        "",
        "| Task | " + " | ".join(f"{s} checks" for s in strategies) + " | Pair status |",
        "|---|" + "|".join("---:" for _ in strategies) + "|---|",
    ]
    for task in tasks:
        cells = []
        available = []
        for strategy in strategies:
            row = latest.get((task, strategy))
            if row and row.get("status") == "complete":
                score = row.get("deterministic", {})
                cells.append(f"{score.get('passed', 0)}/{score.get('total', 0)}")
                available.append(strategy)
            else:
                cells.append("failed/missing")
        lines.append(
            f"| {task} | "
            + " | ".join(cells)
            + f" | {'paired' if len(available) == len(strategies) else 'incomplete'} |"
        )
    lines += ["", "## Failed or incomplete runs", ""]
    failures = [row for row in latest.values() if row.get("status") != "complete"]
    lines.extend(
        [
            f"- {row.get('task_id')} / {row.get('strategy')}: "
            f"{row.get('error', 'no result recorded')}"
            for row in failures
        ]
        or ["None."]
    )
    lines += ["", "## Generation outcome", ""]
    outcomes: dict[tuple[str, str], int] = {}
    for row in latest.values():
        outcome = row.get("generation_outcome")
        if not outcome:
            continue
        reason = row.get("fallback_reason")
        label = f"{outcome} ({reason})" if reason else outcome
        key = row["strategy"], label
        outcomes[key] = outcomes.get(key, 0) + 1
    if outcomes:
        lines.extend(
            f"- {strategy} / {label}: {count}"
            for (strategy, label), count in sorted(outcomes.items())
        )
    else:
        lines.append("Outcome attribution unavailable in these records.")
    lines += [
        "",
        "## Human review",
        "",
        "For subjective comparisons, review anonymized output pairs separately and record a "
        "preference plus notes. The JSONL contains identifiers and provenance, so do not show "
        "it to blinded reviewers; export only shuffled text samples.",
        "",
    ]
    if "legacy" in strategies:
        lines += [
            "## Paired comparison with legacy",
            "",
            "Differences use tasks where both strategies finished and checks were available.",
            "",
            "| Strategy | Pairs | Mean check-rate change (pp) | Mean latency change (s) |",
            "|---|---:|---:|---:|",
        ]
        for strategy in strategies:
            if strategy == "legacy":
                continue
            pairs = [
                (latest[(task, strategy)], latest[(task, "legacy")])
                for task in tasks
                if all(
                    latest.get((task, member), {}).get("status") == "complete"
                    and latest[(task, member)]["deterministic"]["total"]
                    for member in (strategy, "legacy")
                )
            ]
            scores = [
                100 * (a["deterministic"]["passed"] / a["deterministic"]["total"]
                       - b["deterministic"]["passed"] / b["deterministic"]["total"])
                for a, b in pairs
            ]
            timings = [
                a["latency_s"] - b["latency_s"] for a, b in pairs
                if "latency_s" in a and "latency_s" in b
            ]
            delta = f"{mean(scores):+.1f}" if scores else "—"
            latency = f"{mean(timings):+.1f}" if timings else "—"
            lines.append(f"| {strategy} | {len(pairs)} | {delta} | {latency} |")
        lines.append("")
    lines += [
        "## Resource usage",
        "",
        "Means use completed runs with recorded values. GPU memory is periodically "
        "sampled device-wide usage, including the resident model.",
        "",
        "| Strategy | Runs | Latency (s) | Base output tokens | Frontier input tokens | "
        "Frontier output tokens | GPU peak (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in strategies:
        successful = [
            row for row in latest.values()
            if row["strategy"] == strategy and row["status"] == "complete"
        ]
        metrics = [
            [row.get("latency_s") for row in successful],
            [
                row.get("base_usage", {}).get("output_tokens")
                if row.get("base_usage", {}).get("calls") else 0
                for row in successful
            ],
        ]
        for kind in ("input_tokens", "output_tokens"):
            metrics.append([
                row.get("frontier_usage", {}).get(kind)
                if row.get("frontier_usage", {}).get("calls") else 0
                for row in successful
            ])
        metrics.append([row.get("peak_observed_gpu_mib") for row in successful])
        averages = []
        for metric in metrics:
            known = [value for value in metric if value is not None]
            averages.append(f"{mean(known):.1f}" if known else "—")
        lines.append(f"| {strategy} | {len(successful)} | " + " | ".join(averages) + " |")
    lines.append("")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default=str(DEFAULT_CORPUS))
    parser.add_argument("--output", default="evaluation/results.jsonl")
    parser.add_argument("--report", default="evaluation/report.md")
    parser.add_argument("--strategies", default=",".join(STRATEGIES))
    parser.add_argument("--task", action="append", help="Run only this task ID (repeatable)")
    parser.add_argument("--provider-revision", default="", help="Label serving/model revisions")
    parser.add_argument(
        "--full-trace", action="store_true",
        help="Retain raw prompts and continuations for a public or synthetic custom corpus",
    )
    parser.add_argument("--gpu-memory", action="store_true", help="Poll GPU memory with nvidia-smi")
    parser.add_argument(
        "--timeout", type=float, default=900, help="Per-generation deadline in seconds"
    )
    parser.add_argument("--seed", type=int, default=41271)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--sample-budget", type=int, default=12)
    parser.add_argument("--frontier-token-budget", type=int, default=12000)
    parser.add_argument("--base-only-template", choices=("few-shot", "instruction"),
                        default="few-shot")
    parser.add_argument("--base-only-max-tokens", type=int, default=400)
    parser.add_argument("--base-token-budget", type=int, default=4800)
    parser.add_argument("--copy-target", type=float)
    args = parser.parse_args()
    if (
        not 0 < args.top_p <= 1 or not 1 <= args.sample_budget <= 30
        or not 1 <= args.base_token_budget <= 129_600
        or not 1 <= args.base_only_max_tokens <= 1600
        or not 1024 <= args.frontier_token_budget <= 128_000 or args.timeout <= 0
        or (args.copy_target is not None and not 0 <= args.copy_target <= 1)
    ):
        parser.error("Invalid sampling or resource budget")
    if Path(args.output).resolve() == Path(args.report).resolve():
        parser.error("Results and report must use distinct files")
    rows = asyncio.run(evaluate(args))
    write_report(rows, Path(args.report))
    print(f"Wrote {len(rows)} run records; report: {args.report}")


if __name__ == "__main__":
    main()
