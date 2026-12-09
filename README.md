# bug-spotter

Can a small model running on a laptop point at the line where a bug is?

Measured, on 17 real bugs taken from my own repositories. The answer is no, and
the first version of this measurement said yes at 82%.

## How it works

```mermaid
flowchart LR
    A[17 real bugs<br/>from my own repos] --> B[build_test_set.py<br/>embeds each in a 26 line function]
    B --> C[data/test.jsonl<br/>code plus the labelled line]
    C --> D[baseline.py]
    D -->|HTTP to localhost| E[Ollama]
    E --> F[llama3.2:3b or llama3.1:8b]
    F --> D
    D --> G[format, restraint, exact,<br/>precision, and what random scores]
```

No training. No API key. No network. The point was to get a number before
spending a week on fine-tuning, and the number ended the plan.

## Run it

```
ollama pull llama3.2:3b
python3 build_test_set.py
python3 baseline.py llama3.2:3b
```

Any Python 3.9 or newer. Standard library only.

## The result

Three of the 17 cases were cut because they cannot be answered from the snippet
alone. One needs the README of another project, one needs to know that SEC
filings carry inline XBRL, one is only a bug if you know the requirement.
Scoring a model on questions it structurally cannot pass is its own mistake.

```
                      llama3.2:3b    llama3.1:8b
fair cases                     14             14
found the bug                   0              3        21%
mean lines named              3.1            1.8        of ~26
random guessing would score    11%             7%
named the right line only       0              0
output in correct format      100%           100%
restrained, no rewritten code 100%           100%
```

**The 3B is worse than chance.** It names three lines out of twenty six and hits
nothing. Guessing would do better.

**The 8B is about three times chance.** Real signal, and thin.

**Neither ever named the right line and only the right line**, in 34 attempts.

**And both produced perfect, confident output every single time.** Every reply
correctly formatted, nothing rewritten, a tidy `CONFIDENCE: medium` attached.
The shape makes it look trustworthy. The content is close to noise.

## The first version of this said 82%

It used the same 17 bugs as bare snippets, most of them two to six lines long.

On a two line snippet, naming both lines is a guaranteed hit. Eleven of the
fourteen hits came from naming half the file or more. The metric rewarded saying
more, and the model said more.

Two changes fixed it. Each bug moved inside a realistic function of about 26
lines, so naming everything became expensive. And the score stopped accepting
any overlap, because overlap on short code is not a measurement.

`ANY OVERLAP` is still printed by `baseline.py`. It is not a score. It is there
so the distance to `EXACT` stays visible.

## What it killed, and why that was the point

The plan was to fine-tune the 3B to answer in a fixed format and stop inventing
explanations.

The baseline showed format and restraint already at 100% from the prompt alone.
There was nothing to teach. And the one axis with room, finding the bug, is
knowledge rather than behaviour, which is the thing fine-tuning is worst at.

**Two hours, no training run, and the project ended for a reason it could state.**
That is what a baseline is for.

## Where the bugs come from

Every case is a bug I shipped and fixed, traceable to a finding or a commit.
Ten from `sec-filings`, two from `account-triage`, three from the
`llm-code-audit` rules, one from `second-opinion`, one from a logged lesson.

The surrounding code is reconstructed rather than copied, because the repos have
since been fixed. It is written to be boring and correct, so the only wrong line
in each snippet is the labelled one. All 17 parse as valid Python.

The buggy line is marked with a sentinel in `build_test_set.py`, and the line
numbers are computed from those markers rather than typed, so the labels cannot
drift out of step with the code.

## What this does not measure

**Whether a bigger model can do it.** Only two local models were tested.

**Whether more context helps.** Each snippet is one function with no imports
from elsewhere, no tests, no call sites.

**Whether it finds bugs it was not pointed at.** Every snippet is known to
contain exactly one.
