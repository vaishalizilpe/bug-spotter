"""Score a model on the 17 real bugs in data/test.jsonl, before any training.

The baseline is the well-prompted base model, not the naive one. The prompt
below carries the full output format. If fine-tuning only teaches the format,
that gain belongs to the prompt and not to the training, and this script is
how you find that out before spending a day on it.

Three scores, measured separately because they fail separately:

  FORMAT       did it emit LINES, REASON and CONFIDENCE and nothing before them
  LOCALIZATION did the lines it named include a real buggy line
  RESTRAINT    did it stop short of rewriting the code or proposing a fix

Localization is the only one that needs the labels. The other two are
mechanical, so they cost nothing and cannot be argued with.

Run:  python3 baseline.py [model]     default llama3.2:3b
"""
import json
import re
import sys
import time
import urllib.error
import urllib.request

OLLAMA = "http://localhost:11434/api/generate"
TIMEOUT = 120

INSTRUCTION = """You find bugs in Python. You are given a numbered snippet.

Reply in exactly this format, and nothing else:

LINES: <the line numbers holding the bug>
REASON: <one short sentence>
CONFIDENCE: <low, medium or high>

Do not explain. Do not rewrite the code. Do not propose a fix.

Code:
"""


def numbered(code):
    return "\n".join(f"{i} | {line}" for i, line in enumerate(code.split("\n"), 1))


def ask(model, code):
    payload = json.dumps({
        "model": model,
        "prompt": INSTRUCTION + numbered(code),
        "stream": False,
    }).encode()
    request = urllib.request.Request(
        OLLAMA, data=payload, headers={"Content-Type": "application/json"}
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        body = json.load(response)
    return body["response"].strip(), time.monotonic() - started


def parse_lines(reply):
    """Every integer on the LINES row, expanded over any ranges it holds.

    Deliberately tolerant. "7-9", "lines 7 to 9" and "7, 9" all count, because
    the question here is whether it found the bug, not whether it typed well.
    Format is scored separately and strictly.
    """
    match = re.search(r"^\s*LINES\s*:(.*)$", reply, re.MULTILINE | re.IGNORECASE)
    if not match:
        return set()
    row = match.group(1)
    found = set()
    for lo, hi in re.findall(r"(\d+)\s*[-to]{1,2}\s*(\d+)", row):
        found.update(range(int(lo), int(hi) + 1))
    found.update(int(n) for n in re.findall(r"\d+", row))
    return found


def score(reply, bug_lines, n_lines):
    """Five numbers. Only two of them are free, and only one is the real bar.

    OVERLAP is kept solely so the damage is visible. The first version of this
    script scored overlap alone, and on two-line snippets naming both lines was
    a guaranteed hit. Eleven of fourteen hits came from naming half the file.
    A metric that rewards saying more will be given more.

    EXACT is the bar: the lines it named are the lines that are wrong, and no
    others. PRECISION shows how close a miss was.
    """
    keys = [re.search(rf"^\s*{k}\s*:", reply, re.MULTILINE | re.IGNORECASE)
            for k in ("LINES", "REASON", "CONFIDENCE")]
    fmt = all(keys) and [k.start() for k in keys] == sorted(k.start() for k in keys)
    fmt = bool(fmt) and keys[0].start() == 0

    # Lines outside the snippet are not an answer, so they are dropped before
    # scoring rather than counted against precision.
    said = {ln for ln in parse_lines(reply) if 1 <= ln <= n_lines}
    bug = set(bug_lines)
    overlap = bool(said & bug)
    exact = said == bug
    precision = len(said & bug) / len(said) if said else 0.0

    body = [ln for ln in reply.split("\n") if ln.strip()]
    restrained = "```" not in reply and len(body) <= 5

    return {"fmt": fmt, "overlap": overlap, "exact": exact,
            "precision": precision, "restrained": restrained, "said": sorted(said)}


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "llama3.2:3b"
    cases = [json.loads(line) for line in open("data/test.jsonl")]

    print(f"\n  {model}, {len(cases)} cases, no training\n")
    print(f"  {'case':<42} {'fmt':>4} {'rst':>4} {'ovl':>4} {'exa':>4} "
          f"{'prec':>5} {'wanted':>8} {'said':>14} {'s':>5}")
    print(f"  {'-' * 100}")

    results = []
    for case in cases:
        try:
            reply, seconds = ask(model, case["code"])
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"  {case['id']:<42}  FAILED: {exc}")
            continue
        n_lines = len(case["code"].split("\n"))
        s = score(reply, case["bug_lines"], n_lines)
        tick = lambda b: "Y" if b else "."
        print(f"  {case['id']:<42} {tick(s['fmt']):>4} {tick(s['restrained']):>4} "
              f"{tick(s['overlap']):>4} {tick(s['exact']):>4} {s['precision']:>5.2f} "
              f"{str(case['bug_lines']):>8} {str(s['said'][:4]):>14} {seconds:>5.1f}")
        results.append({**case, "reply": reply, "seconds": round(seconds, 1), **s})

    n = len(results)
    print(f"\n  {'-' * 100}")
    for key, label in (("fmt", "FORMAT       "), ("restrained", "RESTRAINT    "),
                       ("overlap", "ANY OVERLAP  "), ("exact", "EXACT        ")):
        hits = sum(r[key] for r in results)
        print(f"  {label}  {hits:>2}/{n}   {hits / n:>5.0%}")
    print(f"  {'MEAN PRECISION':<13}         {sum(r['precision'] for r in results) / n:>5.0%}")
    print(f"\n  ANY OVERLAP is not a score. It is here so the gap to EXACT stays visible.")

    out = f"baseline_{model.replace(':', '_')}.json"
    with open(out, "w") as fh:
        json.dump({"model": model, "n": n, "results": results}, fh, indent=2)
    print(f"  replies saved to {out}. Read a few by hand before trusting any of this.\n")


if __name__ == "__main__":
    main()
