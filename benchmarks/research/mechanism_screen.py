"""Run or resume the public mechanism screens on the local llama.cpp server."""

import argparse
import asyncio
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from openai import APIError
from pydantic import TypeAdapter

from thecla.benchmark import Case, Dataset, Result, check_case, read_jsonl, run
from thecla.config import PipelineConfig, Settings, load_config
from thecla.experiment import digest
from thecla.inference import CallMetrics, load_budget, open_client, openai_generator
from thecla.pipeline import WritingRequest, open_pipeline
from thecla.stages import Instruction

PROFILES = Path("configs/research")
PUBLIC_CASES = Path("benchmarks/research/mechanisms-v1.json")
EDIT_IDS = ("inventory-copyedit", "overdue-slip")
FICTION_IDS = ("library-slot", "mending-ledger", "shoe-receipt")
SOURCE_IDS = ("hall-keys", "paint-samples", "sorter-triage")
PAUSE_S = 5
TRANSFER_CASES = Path("benchmarks/research/copyedit-transfer-v1.json")
COPYEDIT_TASK = (
    "Copyedit this document for obvious grammar and punctuation only. Preserve all other "
    "wording, line breaks, paragraph breaks, voice, facts, and uncertainty. "
    "Return only the corrected document."
)
UNIT_BREAK = re.compile(r"\n{2,}|(?<=[.!?])\s+(?=[A-Z“])")
NUMBERED_SYSTEM = (
    "Copyedit the supplied numbered sentences for obvious grammar, spelling and punctuation. "
    "Read every numbered item, including the last. Some contain run-ons and need a sentence break. "
    "Return a JSON object with one key, replacements. Its value maps each changed item number "
    "to the complete corrected item. Omit items that already read correctly. Preserve the "
    "wording, voice, meaning, and exact details wherever there is no clear error."
)


async def cool_gpu() -> None:
    for _ in range(24):
        process = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await process.communicate()
        if process.returncode != 0:
            raise RuntimeError("Could not read the laptop GPU temperature.")
        if max(int(line) for line in stdout.splitlines()) <= 76:
            return
        await asyncio.sleep(5)
    raise RuntimeError("The GPU has not cooled to 76 C. Resume the saved screen after it cools.")


def profile(name: str) -> PipelineConfig:
    if name == "gemma-direct":
        return load_config(PROFILES / "hillclimb/gemma-direct.toml")
    if name == "gemma-patch":
        candidate = profile("patch-repair")
        provider = profile("gemma-direct").provider
        assert candidate.assembler is not None
        return candidate.model_copy(
            update={
                "name": name,
                "provider": provider,
                "assembler": candidate.assembler.model_copy(update={"provider": provider}),
            }
        )
    path = (
        PROFILES / "qwen-direct.toml"
        if name == "qwen-direct"
        else (PROFILES / "mechanisms" / f"{name}.toml")
    )
    return load_config(path)


def select(dataset: Dataset, ids: Sequence[str]) -> Dataset:
    cases = {case.id: case for case in dataset.cases}
    return Dataset(cases=tuple(cases[identifier] for identifier in ids))


class RepairResult(Settings):
    id: str
    case_id: str
    seed: int
    group: str
    input_run: str
    input_id: str
    authorship: str = "ai"
    text: str
    words: int
    checks: dict[str, bool]
    editor: CallMetrics | None
    edit_ms: float
    error: str | None = None


class NumberedReplacements(Settings):
    replacements: dict[str, str]


async def numbered_copyedit(
    config: PipelineConfig, brief: str, source: str
) -> tuple[str, CallMetrics]:
    units = []
    beginning = 0
    for next_unit in UNIT_BREAK.finditer(source):
        units.append((beginning, next_unit.start()))
        beginning = next_unit.end()
    units.append((beginning, len(source)))
    excerpts = {str(index): source[start:end] for index, (start, end) in enumerate(units, 1)}
    schema = NumberedReplacements.model_json_schema()
    schema["properties"]["replacements"] = {
        "type": "object",
        "properties": {key: {"type": "string", "minLength": 1} for key in excerpts},
        "additionalProperties": False,
    }
    editor = config.assembler
    assert editor is not None
    async with open_client(editor.provider) as client:
        instruction = Instruction(
            editor, openai_generator(client, editor.provider), load_budget(editor.provider)
        )
        output, metric = await instruction.ask(
            NUMBERED_SYSTEM,
            json.dumps({"brief": brief, "items": excerpts}, ensure_ascii=False),
            NumberedReplacements,
            "assemble",
            schema,
        )
    if any(
        key not in excerpts or value != value.strip() or "\n" in value or not value
        for key, value in output.replacements.items()
    ):
        return source, metric
    for key, value in sorted(
        output.replacements.items(), key=lambda edit: int(edit[0]), reverse=True
    ):
        start, end = units[int(key) - 1]
        source = source[:start] + value + source[end:]
    return source, metric


async def revision_screen(
    dataset: Dataset,
    out: Path,
    originals: Sequence[Path],
    *,
    from_source: bool,
    patch_profile: str = "patch-repair",
    numbered: bool = False,
) -> None:
    cases = {case.id: case for case in dataset.cases}
    if from_source:
        plan = [(case.id, 41, patch_profile, "user brief", case.id) for case in dataset.cases]
        texts = {case.id: case.prompt.partition("\n\n")[2] for case in dataset.cases}
        if any(not text for text in texts.values()):
            raise ValueError("Source copyedit cases must have an explicit paragraph boundary.")
    else:
        baselines = [
            (path, row)
            for path in originals
            for row in read_jsonl(path / "results.jsonl", TypeAdapter(Result))
            if row.group == "qwen-direct" and row.case_id in cases
        ]
        if (
            {row.case_id for _, row in baselines} != set(cases)
            or any(row.error or row.seed != 41 for _, row in baselines)
            or len(baselines) != len(cases)
        ):
            raise ValueError("Each revision requires a successful, unique seed-41 baseline.")
        plan = [
            (row.case_id, 41, name, str(path), row.id)
            for path, row in sorted(baselines, key=lambda item: item[1].case_id)
            for name in ("full-repair", "patch-repair")
        ]
        texts = {row.case_id: row.text for _, row in baselines}

    profiles = {name: profile(name) for _, _, name, _, _ in plan}
    manifest = json.dumps(
        {
            "dataset": dataset.model_dump(mode="json"),
            "profiles": {key: config.model_dump(mode="json") for key, config in profiles.items()},
            "from_source": from_source,
            "inputs": {str(path): digest(path / "results.jsonl") for path in originals},
            "plan": plan,
        }
        | ({"numbered_system": NUMBERED_SYSTEM} if numbered else {}),
        indent=2,
        ensure_ascii=False,
    )
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if manifest_path.read_text("utf-8") != manifest:
            raise ValueError("The revision manifest differs from the existing run.")
    else:
        manifest_path.write_text(manifest, encoding="utf-8")
    # Each completed edit is written to a temporary file and then published in one rename.
    for index, (case_id, seed, name, input_run, input_id) in enumerate(plan):
        target = out / f"{index:03}.json"
        if target.exists():
            previous = RepairResult.model_validate_json(target.read_bytes())
            if (
                previous.case_id,
                previous.seed,
                previous.group,
                previous.input_run,
                previous.input_id,
            ) != (case_id, seed, name, input_run, input_id):
                raise ValueError(f"The saved revision does not match the plan at {target}.")
            continue
        await asyncio.sleep(PAUSE_S)
        await cool_gpu()
        case = cases[case_id]
        brief = case.prompt.partition("\n\n")[0] if from_source else case.prompt
        started = perf_counter()
        error = None
        try:
            if numbered:
                text, call = await numbered_copyedit(profiles[name], brief, texts[case_id])
            else:
                async with open_pipeline(profiles[name]) as pipeline:
                    assert pipeline.edit is not None
                    text, call = await pipeline.edit(WritingRequest(prompt=brief), texts[case_id])
        except (ValueError, APIError) as failure:
            error = str(failure) if isinstance(failure, ValueError) else type(failure).__name__
            text, call = "", None
        elapsed_ms = (perf_counter() - started) * 1000
        row = RepairResult(
            id=f"repair-{index:03}",
            case_id=case_id,
            seed=seed,
            group=name,
            input_run=input_run,
            input_id=input_id,
            text=text,
            words=len(text.split()),
            checks=check_case(case, text, len(text.split())),
            editor=call,
            edit_ms=elapsed_ms,
            error=error,
        )
        temp = target.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as file:
            file.write(row.model_dump_json() + "\n")
            file.flush()
            os.fsync(file.fileno())
        temp.replace(target)


async def screen(branch: str, root: Path) -> None:
    dataset = Dataset.model_validate_json(PUBLIC_CASES.read_bytes())
    if branch in ("transfer-qwen", "transfer-gemma", "numbered-qwen", "numbered-gemma"):
        rows = json.loads(TRANSFER_CASES.read_text("utf-8"))
        transfer = Dataset(
            cases=tuple(
                Case(
                    id=row["id"],
                    domain="workplace record",
                    task="edit",
                    length_band="long",
                    prompt=f"{COPYEDIT_TASK}\n\n{row['source']}",
                )
                for row in rows
            )
        )
        direct, patch = (
            ("qwen-direct", "patch-repair")
            if branch.endswith("qwen")
            else ("gemma-direct", "gemma-patch")
        )
        directory = root / branch
        if branch.startswith("numbered"):
            await revision_screen(
                transfer, directory, [], from_source=True, patch_profile=patch, numbered=True
            )
            return
        generation = directory / "direct"
        await run(
            transfer,
            [profile(direct)],
            [41],
            generation,
            include_criteria=False,
            pause_s=PAUSE_S,
            before_trial=cool_gpu,
            resume=generation.exists(),
        )
        await revision_screen(
            transfer, directory / "patches", [], from_source=True, patch_profile=patch
        )
        return
    if branch == "cached-repair":
        await revision_screen(
            select(dataset, SOURCE_IDS + EDIT_IDS),
            root / branch,
            [root / "source-screen", root / "chat-control"],
            from_source=False,
        )
        return
    if branch == "source-copyedit":
        reference = Dataset.model_validate_json(
            Path("benchmarks/research/development-v1.json").read_bytes()
        )
        await revision_screen(
            Dataset(
                cases=select(dataset, EDIT_IDS).cases + select(reference, ["proofread-label"]).cases
            ),
            root / branch,
            [],
            from_source=True,
        )
        return

    ids, names, seeds = {
        "native-matched": (FICTION_IDS, ("native-manuscript", "native-submission"), [41]),
        "native-corrected": (FICTION_IDS, ("native-submission",), [41]),
        "chat-control": (FICTION_IDS + EDIT_IDS, ("qwen-direct",), [41]),
        "action-screen": (FICTION_IDS, ("action-briefing",), [41]),
        "source-screen": (
            SOURCE_IDS,
            ("qwen-direct", "general-briefing", "relation-briefing"),
            [41],
        ),
    }[branch]
    out = root / branch
    await run(
        select(dataset, ids),
        [profile(name) for name in names],
        seeds,
        out,
        include_criteria=False,
        pause_s=PAUSE_S,
        before_trial=cool_gpu,
        resume=out.exists(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "branches",
        nargs="+",
        choices=[
            "native-matched",
            "native-corrected",
            "chat-control",
            "action-screen",
            "source-screen",
            "cached-repair",
            "source-copyedit",
            "transfer-qwen",
            "transfer-gemma",
            "numbered-qwen",
            "numbered-gemma",
        ],
    )
    args = parser.parse_args()
    for branch in args.branches:
        asyncio.run(screen(branch, args.root))


if __name__ == "__main__":
    main()
