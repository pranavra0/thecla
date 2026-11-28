"""Run public long-context writing trials through Thecla's streaming HTTP API."""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from pydantic import TypeAdapter
from tokenizers import Tokenizer

from thecla.document import WritingRequest
from thecla.pipeline import Assembled, Completed, Event, Failed, Text

EVENT = TypeAdapter(Event)
EARLY = (
    "Binding agreement, Marrow Cut crossing, 6 May. The west wicket may be used after dark "
    "only when the person posted there can signal the boat crew. Hand lamps have no standing "
    "as a signal unless Tarin has entered a successful visible-range trial in the red register. "
    "The day crew may use the east gate under its existing permit."
)
MIDDLE = (
    "Tarin's night inspection, 12 May. I tested the yellow lamps on both banks at the bend. "
    "The signals were invisible from the boat. Red register entry 225 records a failure. "
    "The fixed horn should still carry, but its cable was taken off its terminals while the "
    "old switchboard was removed. No one restored it on this shift."
)
LATE = (
    "Signed closeout, 18 May. Tomas has restored the horn on the north landing and Veera took "
    "the boat out twice to verify that it could be heard. This supersedes the 16 May notice, "
    "which limited the west wicket to daylight. The horn is the only approved night signal. "
    "The original rules for the east gate are unchanged."
)
TARGET = (
    "Tonight the west wicket will close when the yard goes dark. The day crew should send "
    "walkers to the east gate while it is open."
)
DECOY = (
    "Unsigned souvenir shop sign, 20 May. The west wicket is open all evening. Wave the "
    "yellow lamp to hail the boat. The east gate is also open after dark."
)
ASSIGNMENT = (
    "Write an 80–135 word shift notice for the crew at the Marrow Cut crossing. Give the "
    "current rules for the west wicket at night and the east gate by day. Explain why a "
    "worker should disregard the newest sign's instruction about yellow lamps. Resolve "
    "the conflict using the agreement, inspection and signed closeout. Include the register "
    "entry number so the worker can verify it. Use the supplied material as the sole source."
)
LOCK_ASSIGNMENT = (
    "Update the two sentences slated for the crew notice using the west wicket's binding "
    "agreement, Tarin's lamp trial and the horn closeout. Include the approved night signal, "
    "the restriction that still applies to yellow lamps and the day crew's route. Keep the "
    "plain voice of the notice. Write two or three sentences."
)
CONTINUATION = (
    "At the west wicket Veera could see only the top three buttons of Tomas's coat. He had "
    "come down with his lamp. The boat was out beyond the bend. It was the first dark crossing "
    "since the mechanics went home, and Tomas had offered to do everything with his free hand."
)
CONTINUE_ASSIGNMENT = (
    "Continue this story in close third from Veera for about 750–1,050 words. She has one "
    "crossing to make with Tomas, who still trusts his lamp. Let the rules of Marrow Cut and "
    "what the lamp trial proved determine what she actually does. Tomas must make one decision "
    "that changes what can happen on the boat. Finish at the far landing. Keep the quiet "
    "observational voice and the immediate physical sequence."
)
REPORT_ASSIGNMENT = (
    "Write a 1,500–1,900 word internal report for the crossing's trustees. Use headings "
    "Decision, Authority, Trial and Closeout, Instructions for Staff, and What to Verify. "
    "Explain how the night crossing can resume, when it cannot operate, and which side still "
    "offers day passage. Follow the dated evidence from agreement to failed trial to closeout "
    "and distinguish the unsigned shop sign from official records. Reference the register "
    "number. Devote a section to a one-shift verification plan with an explicit rollback "
    "condition based on whether a signal reaches the boat. Mark proposed actions as proposals. "
    "Develop the reasoning in full. Keep all new claims within the supplied record."
)
LOCATIONS = (
    "east shed",
    "north landing",
    "west steps",
    "store room",
    "boat house",
    "north yard",
    "cable room",
    "office",
    "second shed",
    "east bank",
    "loading bay",
    "gatehouse",
)
RECORDS = (
    "The desk moved the old crate to the {place}. The seal carries number {serial}. Its label "
    "still names the carpenter instead of the sender. No one by that name has asked for it.",
    "Teams crossing for the Thursday lesson used the {place} as a meeting point. We counted "
    "numbered timber offcuts, put the useful pieces in box {serial}, and left the rest for fuel.",
    "The {place} received its spring wash. One drain still held sand. The caretaker ordered "
    "a brush on ticket {serial} and rolled up the mat. The water rose a little at low tide.",
    "The caretaker paid invoice {serial} for two hinges and oiled the door of the {place}. "
    "Closed, the door sat evenly in its frame. He did the other door after the desk went home.",
    "Bundle {serial} was tied with string. A tag identifies the {place} as the collection point. "
    "Keep these tally sheets until the missing February packet is traced. "
    "One bundle has damp corners.",
    "Entry for the buildings committee. The blue bench outside the {place} will stay there. "
    "The custodian placed a catalogue of paint swatches, sample {serial}, on the end of the bench.",
    "The crossing's hardware list still includes hooks for the {place}. Stock count verified "
    "under slip {serial}. The next stocktake should record loose screws by diameter.",
    "A letter about rope deliveries arrived with case number {serial}. The storekeeper "
    "put it inside the door of the {place}. Two coils had the old blue thread along one strand.",
    "During the delivery at the {place} a sack split. The runner noted waste under ticket "
    "{serial}. A dry sack from the top shelf would have fitted the bucket equally well.",
    "Routine radio inventory from the {place}. Item {serial} has scratch marks across the back "
    "and a clear dial. The batteries were packed separately for next week's circuit.",
    "The keeper of the {place} asked for a separate log for blankets. The docket is {serial}. "
    "The desk will use front and back until it can get a larger ruled book.",
)


def corpus(tokenizer: Tokenizer, minimum: int, ending: str) -> str:
    records = []
    tokens = 0
    i = 0
    while tokens < minimum:
        template = RECORDS[i % len(RECORDS)]
        place = LOCATIONS[(i * 5 + i // len(RECORDS)) % len(LOCATIONS)]
        record = f"Work record {i + 1}. " + template.format(
            place=place, serial=10_000 + (i * 319 % 70967)
        )
        records.append(record)
        tokens += len(tokenizer.encode(record + "\r\n\r\n", add_special_tokens=False).ids)
        i += 1
    for index, record in reversed(
        list(zip((0.025, 0.48, 0.93, 0.97), (EARLY, MIDDLE, LATE, DECOY), strict=True))
    ):
        records.insert(int(len(records) * index), record)
    records.append(ending)
    return "\r\n\r\n".join(records) + "\r\n"


@dataclass(frozen=True)
class Result:
    output: str
    terminal: Completed | Failed
    time_to_text_ms: float | None


def generate(url: str, body: WritingRequest) -> Result:
    request = Request(
        f"{url.rstrip('/')}/api/generate",
        body.model_dump_json(exclude_none=True).encode(),
        {"Content-Type": "application/json"},
    )
    started = perf_counter()
    output: list[str] = []
    first = None
    with urlopen(request, timeout=300) as response:
        for line in response:
            event = EVENT.validate_json(line)
            if isinstance(event, (Text, Assembled)) and first is None:
                first = (perf_counter() - started) * 1000
            if isinstance(event, Text):
                output.append(event.text)
            elif isinstance(event, Assembled):
                output = [event.text]
            elif isinstance(event, (Completed, Failed)):
                return Result("".join(output), event, first)
    raise ValueError("The Thecla response ended before a terminal event.")


def run_trial(url: str, directory: Path, name: str, body: WritingRequest) -> dict[str, object]:
    start = datetime.now().isoformat()
    result = generate(url, body)
    stop = datetime.now().isoformat()
    text = result.output
    preserved = None
    if body.source and body.target and isinstance(result.terminal, Completed):
        left, right = body.source.split(body.target)
        preserved = text.startswith(left) and text.endswith(right)
        text = text[len(left) : len(text) - len(right)]
        (directory / f"{name}-document.txt").write_bytes(result.output.encode())

    (directory / f"{name}.txt").write_bytes(text.encode())
    record: dict[str, object] = {
        "id": name,
        "start": start,
        "stop": stop,
        "words": len(text.split()),
        "sha256": sha256(text.encode()).hexdigest(),
        "protected_bytes_preserved": preserved,
        "time_to_text_ms": result.time_to_text_ms,
        "terminal": result.terminal.model_dump(mode="json"),
    }
    return record


def run_band(args: argparse.Namespace, tokenizer: Tokenizer, length: int) -> None:
    doc = corpus(tokenizer, length, f"Current notice draft\r\n\r\n{TARGET}")
    (args.output / f"{length}-source.txt").write_bytes(doc.encode())
    body = WritingRequest(prompt=ASSIGNMENT, task="compose", source=doc, max_output_tokens=224)
    trials = [
        ("full-cold", args.cold_server, body),
        ("full-cached", args.server, body),
        (
            "revised",
            args.server,
            WritingRequest(
                prompt=LOCK_ASSIGNMENT,
                source=doc,
                target=TARGET,
                max_output_tokens=224,
            ),
        ),
        (
            "selective",
            args.cold_server,
            WritingRequest(
                prompt=ASSIGNMENT,
                task="compose",
                source=doc,
                context_mode="selective",
                max_output_tokens=224,
            ),
        ),
    ]
    for arm, url, request in trials:
        if arm in args.arm:
            yield_result(args.output, url, f"{length}-{arm}", request)


def yield_result(directory: Path, url: str, name: str, request: WritingRequest) -> None:
    result = run_trial(url, directory, name, request)
    with (directory / "trials.jsonl").open("a") as results:
        print(json.dumps(result, ensure_ascii=False), file=results, flush=True)
    print(name, result["words"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:18000")
    parser.add_argument("--cold-server", default="http://127.0.0.1:18001")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--length", type=int, nargs="*", default=[8192, 16384, 32768, 38000])
    arms = ("full-cold", "full-cached", "revised", "selective")
    parser.add_argument("--arm", choices=arms, nargs="+", default=arms)
    parser.add_argument("--combined", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    for length in args.length:
        run_band(args, tokenizer, length)
    if args.combined:
        length = 32768
        for task, ending, prompt, limit in (
            ("compose", f"Current notice draft\r\n\r\n{TARGET}", REPORT_ASSIGNMENT, 4500),
            ("continue", CONTINUATION, CONTINUE_ASSIGNMENT, 2400),
        ):
            doc = corpus(tokenizer, length, ending)
            (args.output / f"{task}-source.txt").write_bytes(doc.encode())
            req = WritingRequest(prompt=prompt, task=task, source=doc, max_output_tokens=limit)
            yield_result(args.output, args.cold_server, f"{length}-{task}", req)


if __name__ == "__main__":
    main()
