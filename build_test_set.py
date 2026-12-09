"""Build data/test.jsonl: 17 real bugs, each inside a realistic amount of code.

Every bug is one I actually shipped and fixed. The surrounding code is
reconstructed rather than copied from the original file, because the repos
have since been fixed. It is written to be boring and correct so the only
wrong line in each snippet is the marked one.

The buggy line carries a `#<<BUG>>` marker. This script finds those lines,
records their numbers and strips the marker, so the labels cannot drift out
of step with the code.

Run:  python3 build_test_set.py
"""
import json
import re

MARK = "#<<BUG>>"

CASES = [

("sec01-hit-at-k-file-not-passage", "sec-filings FINDINGS.md 1",
"checks which file the chunk came from, not whether it holds the answer", '''
"""Retrieval metrics for the eval harness."""
import json
import statistics


def load_golden(path):
    with open(path) as fh:
        return json.load(fh)


def hit_at_k(retrieved, expected_doc, k=3):
    return any(c["source"] == expected_doc for c in retrieved[:k])  #<<BUG>>


def mrr(retrieved, expected_doc):
    for position, chunk in enumerate(retrieved, 1):
        if chunk["source"] == expected_doc:
            return 1.0 / position
    return 0.0


def run(questions, retriever):
    hits, reciprocals = [], []
    for q in questions:
        got = retriever(q["question"], k=10)
        hits.append(hit_at_k(got, q["expected_doc"], k=3))
        reciprocals.append(mrr(got, q["expected_doc"]))
    return {
        "hit_at_3": sum(hits),
        "n": len(hits),
        "mrr": round(statistics.mean(reciprocals), 3),
    }
'''),

("sec13-substring-containment", "sec-filings FINDINGS.md 13",
"substring match on a number is true inside a longer number, 619 inside 120,619", '''
"""Decide whether a retrieved passage contains the expected answer."""


def normalise(text):
    return " ".join(text.split())


def chunk_has_answer(chunk, expected):
    return expected in normalise(chunk["text"])  #<<BUG>>


def rank_of_answer(ranked_chunks, expected):
    for position, chunk in enumerate(ranked_chunks, 1):
        if chunk_has_answer(chunk, expected):
            return position
    return None


def grade_generated(answer_text, expected):
    return expected in normalise(answer_text)


def score_question(ranked_chunks, answer_text, expected):
    return {
        "rank": rank_of_answer(ranked_chunks, expected),
        "answer_correct": grade_generated(answer_text, expected),
    }
'''),

("sec13-over-strict-regex", "sec-filings FINDINGS.md 13",
"rejects every correct answer that ends a sentence, since a sentence final period is a period", '''
"""Second attempt at answer matching, after plain substring was found broken.

Plain `expected in text` matched 619 inside 120,619 and inside 4,619. The
rule below refuses a match when the neighbouring character continues a number.
"""
import re


def build_pattern(expected):
    escaped = re.escape(expected)
    return r"(?<![\\d,.])" + escaped + r"(?![\\d,.])"  #<<BUG>>


def chunk_has_answer(chunk, expected):
    return re.search(build_pattern(expected), chunk["text"]) is not None


def count_matches(chunks, expected):
    return sum(1 for c in chunks if chunk_has_answer(c, expected))


def compare_rules(chunks, expected, old_rule):
    return {
        "bounded": count_matches(chunks, expected),
        "substring": sum(1 for c in chunks if old_rule(c, expected)),
    }
'''),

("sec18-chunk-on-raw-chars", "sec-filings FINDINGS.md 18",
"slices on character count with no regard for word boundaries, so most chunks start mid word", '''
"""Split a filing into overlapping chunks for indexing."""

CHUNK_SIZE = 800
OVERLAP = 150


def chunk_filing(text, source, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size  #<<BUG>>
        chunks.append({
            "text": text[start:end],
            "source": source,
            "offset": start,
        })
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def build_corpus(filings):
    corpus = []
    for source, text in filings.items():
        corpus.extend(chunk_filing(text, source))
    return corpus
'''),

("sec20-sentinel-at-cap", "sec-filings FINDINGS.md 20",
"running out of turns is recorded as the model declining, and those are different outcomes", '''
"""The agentic search loop. Searches, reads, decides, repeats."""

MAX_TURNS = 8


def run_loop(question, model, index):
    evidence = []
    for turn in range(MAX_TURNS):
        decision = model.decide(question, evidence)
        if decision.kind == "answer":
            return {"answer": decision.text, "turns": turn + 1}
        if decision.kind == "search":
            evidence.extend(index.search(decision.query, k=3))
            continue
        raise ValueError(f"unknown decision kind: {decision.kind}")
    return {"answer": "could not answer", "turns": MAX_TURNS}  #<<BUG>>


def run_all(questions, model, index):
    return [run_loop(q["question"], model, index) for q in questions]
'''),

("sec20-answer-shares-search-budget", "sec-filings FINDINGS.md 20",
"spending the last turn on the answer costs a search, so forcing an answer and allowing a search share one budget", '''
"""Second attempt at the loop, after it was found returning a sentinel at the cap.

The cap is now handled by forcing an answer on the final turn rather than
giving up.
"""

MAX_TURNS = 8


def run_loop(question, model, index):
    evidence = []
    for turn in range(MAX_TURNS):
        if turn == MAX_TURNS - 1:  #<<BUG>>
            return {"answer": model.answer(question, evidence), "forced": True}
        decision = model.decide(question, evidence)
        if decision.kind == "answer":
            return {"answer": decision.text, "forced": False}
        evidence.extend(index.search(decision.query, k=3))
    raise AssertionError("unreachable")


def count_hops(result):
    return len(result.get("evidence", []))
'''),

("sec20-partial-answer-scored-as-assertion", "sec-filings FINDINGS.md 20",
"an answer that states one fact and declines the question is scored as a clean assertion", '''
"""Blind extraction for the LLM judge.

The extractor never sees the expected answer. It reduces a generated answer to
either a claim or a refusal, and the comparison happens afterwards.
"""
import re

NUMBER = re.compile(r"[\\d][\\d,.]*\\s*(?:billion|million|%)?")
REFUSAL_PHRASES = ("cannot", "unable to find", "not stated", "does not say")


def find_numeric_claims(text):
    return NUMBER.findall(text)


def extract_claim(answer_text):
    for fact in find_numeric_claims(answer_text):
        return f"ASSERTED: {fact}"  #<<BUG>>
    return "REFUSED"


def judge(answer_text, expected):
    claim = extract_claim(answer_text)
    if claim == "REFUSED":
        return "refused"
    return "correct" if expected in claim else "wrong"
'''),

("sec09-xbrl-not-stripped", "sec-filings FINDINGS.md 9",
"stripping tags keeps the inline XBRL header contents, so part of the corpus is machine codes with no readable text", '''
"""Fetch filings from EDGAR and reduce them to plain text."""
import re
import urllib.request

HEADERS = {"User-Agent": "research-script contact@example.com"}


def fetch(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def to_text(raw):
    raw = re.sub(r"(?is)<script.*?</script>", " ", raw)
    raw = re.sub(r"(?is)<style.*?</style>", " ", raw)
    text = re.sub(r"<[^>]+>", " ", raw)  #<<BUG>>
    text = re.sub(r"&nbsp;?", " ", text)
    return text


def fetch_filing(url):
    return to_text(fetch(url))
'''),

("sec09-tabs-added-then-deleted", "sec-filings FINDINGS.md 9",
"the tabs inserted to mark table cells are collapsed away by the whitespace pass below", '''
"""Reduce filing HTML to text while keeping some document structure.

Closing paragraph, row and heading tags become newlines so the chunker can see
where blocks end. Closing cell tags become tabs so columns survive.
"""
import re


def to_text(raw):
    raw = re.sub(r"(?i)</(p|tr|h[1-6])>", "\\n", raw)
    raw = re.sub(r"(?i)</t[dh]>", "\\t", raw)
    raw = re.sub(r"(?is)<script.*?</script>", " ", raw)
    text = re.sub(r"<[^>]+>", "", raw)
    text = re.sub(r"[ \\t]+", " ", text)  #<<BUG>>
    text = re.sub(r"\\n{3,}", "\\n\\n", text)
    return text.strip()


def count_structured(chunks):
    return sum(1 for c in chunks if "\\t" in c["text"])
'''),

("sec19-cli-runs-weakest-retriever", "sec-filings FINDINGS.md 19",
"the entry point runs lexical retrieval alone while the README documents hybrid plus reranking", '''
"""Command line entry point. The README describes a three stage pipeline."""
import pickle
import sys


def retrieve(query, index, k=3):
    """Lexical only. TF-IDF over the chunk matrix."""
    return _tfidf_top_k(query, index, k)


def retrieve_hybrid(query, index, k=50, weight=0.2):
    """Lexical blended with embeddings at the configured weight."""
    return _blend(_tfidf_top_k(query, index, k), _embed_top_k(query, index, k), weight)


def rerank(query, candidates, k=3):
    """Cross encoder over the hybrid candidates."""
    scored = [(_cross_encoder(query, c), c) for c in candidates]
    return [c for _, c in sorted(scored, key=lambda p: -p[0])[:k]]


if __name__ == "__main__":
    with open("index.pkl", "rb") as fh:
        index = pickle.load(fh)
    results = retrieve(sys.argv[1], index, k=3)  #<<BUG>>
    for chunk, score in results:
        print(f"{score:.3f}  {chunk['text'][:200]}")
'''),

("triage-percentile-tie-collapse", "account-triage README",
"counting only strictly smaller values sends every tied account to zero, and ties are the normal case", '''
"""Rank each account against the others in its own segment."""
from collections import defaultdict

SIGNALS = ["value_gap", "usage_decline", "went_dark", "escalated"]


def percentile(values, v):
    below = sum(1 for x in values if x < v)
    return below / len(values)  #<<BUG>>


def score_within_segment(signals):
    by_segment = defaultdict(list)
    for account_id, s in signals.items():
        by_segment[s["account"]["segment"]].append(account_id)

    for ids in by_segment.values():
        for name in SIGNALS:
            values = [signals[i][name] for i in ids]
            for i in ids:
                signals[i][name + "_pct"] = percentile(values, signals[i][name])
    return signals
'''),

("triage-reason-never-varies", "account-triage README",
"returns the category with no specifics, so every row on the list carries the same sentence", '''
"""Attach a reason to each account on the call list."""

REASONS = {
    "value_gap": "not using the features that matter for their segment",
    "usage_decline": "fewer people logging in than last quarter",
    "went_dark": "stopped appearing in usage",
    "escalated": "flagged by another team",
}


def driving_signal(signals):
    return max(SIGNALS, key=lambda s: WEIGHTS[s] * signals[s + "_pct"])


def reason_for(signals):
    driver = driving_signal(signals)
    return REASONS[driver]  #<<BUG>>


def build_call_list(signals, top_n=10):
    ranked = sorted(signals.values(), key=lambda s: -s["score"])[:top_n]
    return [(s["account"]["account_id"], s["score"], reason_for(s)) for s in ranked]
'''),

("secondop-httperror-caught-by-urlerror", "second-opinion git history",
"HTTPError subclasses URLError, so a 404 for a missing model is reported as a dead server", '''
"""Ask a model running on this machine and return what it said."""
import json
import time
import urllib.error
import urllib.request

MODEL = "llama3.1:8b"
OLLAMA = "http://localhost:11434/api/generate"
TIMEOUT = 60


def ask_local(question):
    payload = json.dumps({"model": MODEL, "prompt": question, "stream": False}).encode()
    request = urllib.request.Request(
        OLLAMA, data=payload, headers={"Content-Type": "application/json"}
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        body = json.load(response)
    return body["response"].strip(), time.monotonic() - started


def second_opinion(question):
    try:
        answer, seconds = ask_local(question)
    except TimeoutError:
        return f"No answer: {MODEL} did not respond within {TIMEOUT}s."
    except urllib.error.URLError as exc:  #<<BUG>>
        return f"No answer: cannot reach Ollama at {OLLAMA} ({exc.reason}). Is it running?"
    return f"{MODEL}, answered in {seconds:.1f}s:\\n\\n{answer}"
'''),

("audit-r1-first-block-assumed-text", "llm-code-audit rule R1",
"the first content block is a thinking block when extended thinking is on, and this raises", '''
"""Thin wrapper over the Messages API."""
import os

import anthropic

MODEL = "claude-sonnet-4-5"
MAX_TOKENS = 2000

CLIENT = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def ask(question, thinking_budget=None):
    kwargs = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": question}],
    }
    if thinking_budget:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
    response = CLIENT.messages.create(**kwargs)
    return response.content[0].text  #<<BUG>>


def ask_many(questions, **kwargs):
    return [ask(q, **kwargs) for q in questions]
'''),

("audit-r2-client-per-request", "llm-code-audit rule R2",
"the client is built inside a function that runs once per request, so every call opens a new connection", '''
"""Answer a question using only the retrieved context."""
import os

import anthropic

MODEL = "claude-sonnet-4-5"
MAX_TOKENS = 1000

PROMPT = """Answer using ONLY the context below. If it does not contain the
answer, say so explicitly and do not guess.

Context:
{context}

Question: {question}"""


def answer(question, chunks):
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])  #<<BUG>>
    context = "\\n\\n---\\n\\n".join(c["text"] for c in chunks)
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": PROMPT.format(
            context=context, question=question)}],
    )
    return next(b.text for b in response.content if b.type == "text")


def run_eval(questions, retriever):
    return [answer(q["question"], retriever(q["question"])) for q in questions]
'''),

("audit-r3-no-error-handling", "llm-code-audit rule R3",
"a network call with no error handling takes the whole batch down when the API fails once", '''
"""Grade a batch of generated answers with an LLM judge."""
import os

import anthropic

MODEL = "claude-sonnet-4-5"
CLIENT = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

RUBRIC = """Reply with exactly one word, CORRECT or WRONG.

Answer: {answer}
Expected: {expected}"""


def grade_one(answer_text, expected):
    response = CLIENT.messages.create(  #<<BUG>>
        model=MODEL,
        max_tokens=10,
        messages=[{"role": "user", "content": RUBRIC.format(
            answer=answer_text, expected=expected)}],
    )
    verdict = next(b.text for b in response.content if b.type == "text")
    return verdict.strip().upper() == "CORRECT"


def grade_all(pairs):
    return [grade_one(a, e) for a, e in pairs]
'''),

("toolkit-relative-lift-zero-control", "CLAUDE.md lessons learned 2026-04-28",
"a control rate of zero divides by zero, and the guard that was added returned 0 silently instead", '''
"""Experiment statistics. Deterministic, computed before anything is narrated."""
import math


def conversion_rate(conversions, visitors):
    if visitors == 0:
        raise ValueError("no visitors in this arm")
    return conversions / visitors


def absolute_lift(control_rate, variant_rate):
    return variant_rate - control_rate


def relative_lift(control_rate, variant_rate):
    if control_rate == 0:
        return 0.0  #<<BUG>>
    return (variant_rate - control_rate) / control_rate


def standard_error(rate, n):
    return math.sqrt(rate * (1 - rate) / n)


def summarise(control, variant):
    cr = conversion_rate(*control)
    vr = conversion_rate(*variant)
    return {"absolute": absolute_lift(cr, vr), "relative": relative_lift(cr, vr)}
'''),

]


def build(code_with_marks):
    lines = code_with_marks.strip("\n").split("\n")
    bug_lines, cleaned = [], []
    for number, line in enumerate(lines, 1):
        if MARK in line:
            bug_lines.append(number)
            line = re.sub(r"\s*" + re.escape(MARK) + r"\s*$", "", line)
        cleaned.append(line)
    if not bug_lines:
        raise ValueError("no bug marked")
    return "\n".join(cleaned), bug_lines


def main():
    rows = []
    for case_id, source, reason, code in CASES:
        cleaned, bug_lines = build(code)
        rows.append({
            "id": case_id,
            "source": source,
            "code": cleaned,
            "bug_lines": bug_lines,
            "reason": reason,
        })

    with open("data/test.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    lengths = [len(r["code"].split("\n")) for r in rows]
    print(f"  wrote {len(rows)} cases to data/test.jsonl")
    print(f"  lines per snippet: min {min(lengths)}  median "
          f"{sorted(lengths)[len(lengths) // 2]}  max {max(lengths)}")
    print(f"  marker left behind anywhere: "
          f"{any(MARK in r['code'] for r in rows)}")


if __name__ == "__main__":
    main()
