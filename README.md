![noopgate: 22 of 29 changes kept by public loops held up](docs/cover.png)

# noopgate

[![Tests](https://github.com/hei1sme/noopgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hei1sme/noopgate/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-214CE8)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-214CE8)](LICENSE)

**Your research agent says it found ten improvements. How many are real?**

An agent edits training code, trains once, sees a higher score and keeps the edit. But the same code with another
seed also gives another score, so the rise may be luck. noopgate is a small Python library and command line that
checks this at two moments:

- **after the loop:** `noopgate audit` takes a finished loop from its git history, runs every kept change again
  with new seeds, and says for each one: held up, did not hold up, or not enough evidence;
- **during the loop:** `noopgate try` keeps an edit only if repeated runs beat the noise.

![Verdicts for the changes that our own loops and five public loops kept](docs/audit.png)

## Results in short

- **Five loops published by others.** Of 29 kept changes, 22 held up on ten new seeds, 1 did not, and 6 lack evidence. The gain of
  the whole loop held in all five (95% to 132% of the claim, on different hardware). Nearly all changes without support
  claimed less than the seed noise, and the authors had already questioned four of these seven.
- **Our own loops.** We ran 48 small loops of our own on three tasks. The share of kept changes that held up on ten new seeds
  was 27%, 32% and 76%. Where the kept steps were smaller than the seed noise, the loops had really gained only 63%
  and 53% of what they claimed. Where the steps were large, almost all of the gain was real.
- **Is the audit right?** On 1,949 loops with a known truth, the loops claimed 2.28 SD of gain, the truth was 1.13 and the
  audit measured 1.12. A wrong "held up" appeared in 3.9% of the loops.
- **Gate.** In 50 edits that do nothing, keep-if-better kept 2.92. Testing every edit at the 1% level kept 0.30, for 15
  times the training runs.

Five loops from four careful authors do **not** show how often published loops hold up, and our own loops are scripted, on small CPU
tasks. All tables, failures and limits: **[technical report](docs/REPORT.md)**.

## Quick start

Python 3.11 or later. Tested on Linux with Python 3.12.

```bash
git clone https://github.com/hei1sme/noopgate.git && cd noopgate
python -m venv .venv && source .venv/bin/activate
pip install -e ".[example]"
python examples/finished_loop/run.py    # make a small finished loop, then audit it; a minute or two on a CPU
```

The example ends like this. The second change only reads the training data in reverse order, so it cannot help,
and the audit does not confirm it:

```text
commit	val_acc	status	description
1c4f23f	0.925	keep	baseline
-	0.9125	discard	no effect: draw one random number first
-	0.925	discard	no effect: flip the sign of the first weights
8697d82	0.9525	keep	more epochs (10 to 20)
0538843	0.955	keep	no effect: read each shuffled order backwards
-	0.95	discard	lower learning rate (0.4 to 0.3)
-	0.935	discard	no effect: flip the sign of the last weights
-	0.9375	discard	wider hidden layer (16 to 32)
-	0.94	discard	no effect: draw two more random numbers first

Wrote (temporary folder)/audit/audit.toml with 3 kept versions. Check files, command, direction and seed_edits before you run the audit.
| # | Kept change | Claimed gain | Gain on new seeds (95% interval) | Verdict |
|---:|---|---:|---:|---|
| 1 | more epochs (10 to 20) | +0.0275 | +0.02962 (+0.02356 to +0.03569) | held up |
| 2 | no effect: read each shuffled order backwards | +0.0025 | -0.0015 (-0.006874 to +0.003874) | not enough evidence |

1 held up, 0 did not hold up, 1 not enough evidence; 0 could not be run.
First to last version: +0.02812 on new seeds (+0.02044 to +0.03581); the loop's own scores say +0.03.
```

## Audit your own loop

Your loop needs a git commit for every kept change. If it also has a `results.tsv` with the columns `commit`,
`status` and a score, noopgate writes a first draft of the settings:

```bash
mkdir my-audit
noopgate -C my-audit draft path/to/loop --score val_loss
noopgate -C my-audit audit
```

Check `my-audit/audit.toml` before the second command:

```toml
repo = "path/to/loop"
files = ["train.py"]                      # the files the agent could change; all others stay at the first version
command = "python {src}/train.py"         # {src} is a fresh copy of the version under test
metric = "val_loss"                       # the script must print a line such as "val_loss: 0.41"
direction = "min"
seeds = 10
seed_edits = [["train.py", "SEED = \\d+", "SEED = {seed}"]]   # file, pattern, replacement
```

If the script takes the seed as an option, write `--seed {seed}` in the command and drop `seed_edits`. The audited
repository is only read. An audit that is stopped continues where it was. Results land in `runs.jsonl`,
`audit.json` and `AUDIT.md`.

**An audit runs the loop's code.** Read code that is not yours first, and run it without your files, logins and
network. `audits/sandbox.sh` shows one way on Linux.

### What the verdicts mean

| Verdict | Meaning |
|---|---|
| held up | the gain is above zero on the new seeds |
| did not hold up | not shown above zero, and shown to be less than half of the claim |
| not enough evidence | neither. The change may be useless, or its gain may be too small for this many seeds |

## Gate a running loop

```bash
python examples/digits/demo.py          # a scripted loop with six edits
```

| Step | What happens |
|---|---|
| `noopgate init` | saves your files as the baseline and starts the log |
| `noopgate measure` | runs the unchanged code 10 times and shows how much the score moves on its own |
| `noopgate try` | tests your edited files against the incumbent, both with new seeds: keep, discard, or run more |
| `noopgate confirm` | opens the sealed test once: final code against the baseline. The opening is logged first |
| `noopgate log` | checks the log and lists every attempt, also the discarded and the interrupted ones |

The settings are in a `noopgate.toml`; see [the example](examples/digits/noopgate.toml). Exit codes let a loop act on the
answer: 0 keep or confirmed, 1 discard or not confirmed, 2 could not decide. As a library:

```python
from noopgate import Gate

gate = Gate(looks=(5, 10), alpha=0.01)
verdict, new, old = gate.decide(train_new, train_old)   # two functions that return one fresh score each
print(verdict.action, verdict.p, verdict.gain)
```

**Which level?** The default, 5% for each edit, still lets false keeps add up in a long loop. `alpha = 0.01` was the
better trade in our tests. `alpha_for = "loop"` protects the whole loop, but it misses most small gains. In every
case, report only what `confirm` shows.

Fifty edits that do nothing, scores from real training runs of a small network:

| Rule | false keeps in 50 edits | loops with at least one | gain reported (SD), truth 0 | loops with a false sealed claim | runs in the loop |
|---|---:|---:|---:|---:|---:|
| keep-if-better | 2.92 ± 0.03 | 96.9% | 1.63 ± 0.02 | 4.5% | 50 |
| 2-SD margin | 0.37 ± 0.01 | 36.0% | 0.59 ± 0.02 | 0.9% | 50 |
| plain Welch | 0.43 ± 0.01 | 41.4% | 0.42 ± 0.01 | 2.5% | 250 |
| noopgate 5% | 1.67 ± 0.03 | 81.0% | 1.76 ± 0.03 | 4.3% | 745 |
| noopgate 1% | 0.30 ± 0.01 | 25.9% | 0.35 ± 0.02 | 0.9% | 753 |
| noopgate loop 5% | 0.02 ± 0.00 | 1.7% | 0.02 ± 0.00 | 0.2% | 753 |

A loop with 35 no-effect edits, three real improvements and two harmful edits:

| Rule | true gain (SD) | gain reported (SD) | real improvements kept, of 3 | harmful edits kept, of 2 | no-effect edits kept | runs in the loop |
|---|---:|---:|---:|---:|---:|---:|
| keep-if-better | 1.08 ± 0.02 | 2.22 ± 0.03 | 0.99 ± 0.02 | 0.07 ± 0.01 | 2.96 ± 0.04 | 40 |
| 2-SD margin | 0.42 ± 0.02 | 0.90 ± 0.02 | 0.30 ± 0.01 | 0.00 ± 0.00 | 0.20 ± 0.01 | 40 |
| plain Welch | 1.36 ± 0.01 | 1.64 ± 0.02 | 1.07 ± 0.01 | 0.00 ± 0.00 | 0.39 ± 0.01 | 200 |
| noopgate 5% | 1.78 ± 0.01 | 3.05 ± 0.03 | 1.70 ± 0.01 | 0.00 ± 0.00 | 1.24 ± 0.02 | 594 |
| noopgate 1% | 1.55 ± 0.01 | 1.95 ± 0.02 | 1.21 ± 0.01 | 0.00 ± 0.00 | 0.22 ± 0.01 | 603 |
| noopgate loop 5% | 1.09 ± 0.02 | 1.22 ± 0.02 | 0.74 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.00 | 607 |

## Limits

- Everything was measured on small models, on a laptop. Your numbers will differ.
- New seeds test training luck. They do not test whether a loop overfitted its validation data.
- `{seed}` must really control the randomness, and runs must not share state such as caches.
- The sealed test is a rule and a record, not a lock. An agent with shell access can read the test data.
- The log notices edited lines. It does not stop someone from rewriting the whole file.
- If the agent may edit the scoring code, it can cheat. noopgate trusts the number your script prints.
- One loop per folder, one command at a time.

## Related work

- [autoresearch-training-audit](https://github.com/i-akruti/autoresearch-training-audit) is the closest: a careful audit of one public loop on
  H100 GPUs, with the data to check it.
- [avrl-autoresearch](https://github.com/Rustom1234/avrl-autoresearch) and [self-refuting-swarm](https://github.com/Jamestilfords/self-refuting-swarm) re-test what their own loops kept.
- [HillClimbAnything](https://github.com/JaiS1/HillClimbAnything), [honest-autoresearch](https://github.com/coalfire-create/honest-autoresearch),
  [sealed-eval](https://github.com/rkparikh77/sealed-eval) and [ASSERT-KTH/autoresearch](https://github.com/ASSERT-KTH/autoresearch) gate a running loop.
- [Jalaian and Dasari, 2026](https://arxiv.org/abs/2612.36359) compare decision rules and inspired the gate.

noopgate is not the first of its kind. None of these tools was run or compared here, and no code was taken from them.

## Development

```bash
pip install -e ".[bench,test]"
pytest
python bench/report.py      # rebuilds this README, the report and the figures from the saved results
```

This README is generated from `docs/readme_text.md`.

## Licence and credits

MIT. The digits come from the UCI "Optical Recognition of Handwritten Digits" data
([CC BY 4.0](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)), loaded through
scikit-learn and not stored here. The table task uses scikit-learn's bundled diabetes data, the text task the "tiny
Shakespeare" file of [char-rnn](https://github.com/karpathy/char-rnn), downloaded when needed. Built by
[Le Nguyen Gia Hung](https://heiisme.me) with the help of Claude Code.
