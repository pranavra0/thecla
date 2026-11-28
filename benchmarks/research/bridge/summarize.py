"""Report fixture accuracy and masked-reader outcomes using the frozen bridge archives."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def read(file):
    return json.loads((HERE / file).read_text())


def index(file):
    return {(r["id"], r["candidate"], r["end"]): r["logp"] for r in read(file)}


def report(name, score):
    prepared = matched_both = sufficient = agree = 0
    for item in read("cases.json"):
        k = item["id"]
        hits = [max(range(2), key=lambda i: score(k, f"fixture-{i}", e)) == e for e in range(2)]
        prepared += sum(hits)
        matched_both += all(hits)
    for p in read("reading.json")["pairs"]:
        k, e = p["id"], p["ending"]
        seed = max((41, 42), key=lambda s: score(k, f"direct-{e}-{s}", e))
        sufficient += next(p[x]["sufficient"] for x in "AB" if p[x]["seed"] == seed)
        agree += p["preferred_seed"] == seed
    print(
        name,
        "fixture",
        prepared,
        "/12; both",
        matched_both,
        "/6; sufficient",
        sufficient,
        "/12; reader preference",
        agree,
        "/10",
    )


def main():
    for file in ("base.json", "qwen3-8b-instruct.json", "gemma-3-4b-it.json"):
        data = index(file)
        report(file, lambda k, n, e, scores=data: scores[k, n, e])
        correct = sum(
            max((0, 1), key=lambda a: data[k, f"rule-{r}-{a}", e]) == (r ^ e)
            for k, *_ in read("bindings.json")
            for r in (0, 1)
            for e in (0, 1)
        )
        print("binding", correct, "/24")
    data = index("probe-base.json")

    def odds(k, n, e):
        return data[k, n + "-Yes", e] - data[k, n + "-No", e]

    report("generic", lambda k, n, e: odds(k, "generic-" + n, e))
    # The address question asks about the new address; only its second outcome is affirmative.
    report("fact (oracle)", lambda k, n, e: (-1) ** (e ^ (k == "notice")) * odds(k, "fact-" + n, 0))


if __name__ == "__main__":
    main()
