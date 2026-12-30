# Do the improvements a research loop keeps survive a second look?

*Technical report for noopgate 0.1.0. Built by `bench/report.py` from the files in `bench/results/`. The words
are in `docs/report_text.md`; edit those, not this file.*

## Questions

1. **After the loop:** when a finished research loop is run again with new seeds, what share of its kept changes
   holds up, and does the claimed gain shrink?
2. **During the loop:** how many no-effect changes does a keep-if-better loop accept, and what does it cost to
   bring that number down?

## Short answers

1. It depends on how large the gains are next to the seed noise. In our own small loops, the share of kept changes that
   **held up on ten new seeds was 27% (digits), 32% (table) and 76% (text)**. On digits and table the typical kept
   change claimed about a third of an SD, and with 100 further seeds the loops had really gained 63% and 53% of what
   they claimed. On text the typical change claimed 4.0 SD, and 96% of the gain was still there on the ten audit seeds. We had
   predicted that fewer than half would hold up in every task; for text that was wrong.
2. Keep-if-better kept **2.92 useless edits in a loop of 50** (scores from real training runs). Testing each edit at the usual 5%
   level only lowered that to 1.67, for 15 times the training runs. A 1% level gave 0.30, and 5% shared by the
   whole loop gave 0.02, but that last rule missed most real gains.

The loops behind answer 1 are **ours and scripted**. They are not a sample of published research loops. Five
public loops are prepared for the same audit and have **not been run yet**.

![Verdicts for the changes that our loops kept](audit.png)

## Background

An autonomous research loop edits training code, trains, and keeps the edit if the score rose. Closest work:

- Jalaian and Dasari ([arXiv:2612.36359](https://arxiv.org/abs/2612.36359)) read the code of 18 deployed loops: 16 keep an
  edit after one run, and none enforces a noise estimate in code. They compare decision rules by replay.
- [autoresearch-training-audit](https://github.com/i-akruti/autoresearch-training-audit) (Akruti Acharya, AlphaSignal) reran
  13 configurations of one public loop on H100 GPUs. 74.9% of the logged gain survived, and none of four selected
  small changes was settled. This is the closest work to question 1.
- [avrl-autoresearch](https://github.com/Rustom1234/avrl-autoresearch) reports that about 5 of 7 edits kept by its own naive
  loops failed one rerun on a fresh seed.
- [self-refuting-swarm](https://github.com/Jamestilfords/self-refuting-swarm) judged fixed proposals against a sealed test set and found
  that 56 to 85% of the accepts of a keep-if-better rule were not confirmed.

What is added here: a tool that audits any finished loop kept in git, tested on loops whose truth is known. Part of
our GitHub search was rate limited, so other tools like it may exist.

## Part 1: auditing a finished loop

### Method

Every kept version runs with the same ten new seeds. A change is tested on top of the version it was added to,
seed by seed, with a one-sided paired t-test. The [plan](../audits/PLAN.md) was committed before the loops ran.

- **held up:** the gain is above zero.
- **did not hold up:** not shown above zero, and shown to be below half of the claim.
- **not enough evidence:** neither. This does not mean the change is useless.

Holm's correction keeps the chance of any wrong "held up" in one loop at about 5%.

### Does the audit tell the truth?

We audited 1,949 simulated loops whose scores were drawn from real training runs, so the true effect of every
change was known. 73% of the changes these loops kept did nothing. On average the loops claimed a gain of 2.28 SD;
the truth was 1.13 SD, and the audit measured 1.12 SD. 3.9% of the loops got a wrong "held up".

| Audit seeds and true effect | kept changes | held up | did not hold up | not enough evidence |
|---|---:|---:|---:|---:|
| 5 seeds, no effect | 5,962 | 1.0% | 4.2% | 94.8% |
| 5 seeds, helps | 2,085 | 29.8% | 0.6% | 69.6% |
| 5 seeds, harms | 172 | 0.0% | 12.2% | 87.8% |
| 10 seeds, no effect | 5,953 | 1.3% | 8.0% | 90.7% |
| 10 seeds, helps | 2,043 | 65.8% | 0.4% | 33.8% |
| 10 seeds, harms | 132 | 0.0% | 30.3% | 69.7% |
| 20 seeds, no effect | 6,039 | 1.3% | 14.7% | 83.9% |
| 20 seeds, helps | 2,000 | 81.5% | 0.6% | 17.9% |
| 20 seeds, harms | 124 | 0.0% | 50.8% | 49.2% |

With normal noise, over 30 settings, the worst share of loops with a wrong "held up" was 5.5%, and with a wrong
"did not hold up" 4.9%.

### Our own loops

Three small tasks: digits (NumPy network), table (boosted trees on 442 patients), text (tiny character
transformer). Each loop tries 25 or 26 single-setting edits once, in random order, with one fixed training seed.
Ranges are 95% intervals from resampling whole loops. They are too narrow, because the loops of a task share the
audit seeds and the list of edits.

| Task | loops | kept changes | held up | did not hold up | not enough evidence |
|---|---:|---:|---:|---:|---:|
| digits | 20 | 107 | 27% (21 to 35%) | 3% (0 to 6%) | 70% (62 to 77%) |
| table | 20 | 114 | 32% (23 to 42%) | 9% (4 to 15%) | 60% (46 to 71%) |
| text | 8 | 66 | 76% (64 to 86%) | 6% (1 to 12%) | 18% (8 to 31%) |

| Task | gain claimed by the loop | gain on the 10 audit seeds | gain on 100 further seeds | median claimed step, in SDs of the seed noise |
|---|---:|---:|---:|---:|
| digits | 0.0487 | 0.0399 (82%) | 0.0307 (63%) | 0.3 |
| table | 0.0642 | 0.0436 (68%) | 0.0337 (53%) | 0.3 |
| text | 0.3195 | 0.3065 (96%) | not run | 4.0 |

Five edits per list only change the random stream, so they cannot help. The loops kept 44 of these; 1
of them "held up". Comparing the same version with itself gave p <= 0.05 in 10 of 335 checks (3.0%; about 5% is expected).

**Why is text so different?** The last column gives the likely reason. It was added after seeing the results, so it is
an explanation and not a tested prediction. The tiny transformer is far from well tuned, so many edits bring gains
that are several times larger than the seed noise, and one run is enough to see them. On the other two tasks the
kept steps are smaller than the noise. With three tasks this cannot be more than a suggestion.

### What is behind "not enough evidence"?

For the two cheap tasks, 100 further seeds show what the changes really do ("helps" or "harms" when the 95%
interval excludes zero):

| Verdict from 10 seeds | helps | harms | still too small to tell |
|---|---:|---:|---:|
| digits: held up | 29 | 0 | 0 |
| digits: did not hold up | 0 | 3 | 0 |
| digits: not enough evidence | 43 | 7 | 25 |
| table: held up | 35 | 0 | 1 |
| table: did not hold up | 0 | 7 | 3 |
| table: not enough evidence | 21 | 5 | 42 |

So "not enough evidence" often hides a small real gain: 43 of 75 such changes on digits help. Ten seeds are too few
for them. Calling all of these changes fake would be wrong.

### Predictions against results

| Prediction | Result (digits / table / text) | Held? |
|---|---|---|
| 1. fewer than half of the kept changes hold up, in every task | 27% / 32% / 76% | **no** |
| 2. the re-measured gain is smaller than the claimed gain, in every task | 82% of the claim / 68% of the claim / 96% of the claim | yes |
| 3. a planted no-effect edit holds up in at most 3 of 48 loops | 1 | yes |
| 4. not enough evidence is more common than did not hold up, in every task | 75 against 3 / 68 against 10 / 12 against 4 | yes |

### Public loops: prepared, not run

We listed 1,393 repositories with a permissive licence that mention autoresearch. Only 26 have a log in which at
least 4 kept rows name a commit that still exists. The [plan](../audits/PLAN.md) gives the rule and the reason for every
exclusion. Five loops from four repositories are ready in `audits/`. Three of the four authors had already warned
about noise in their own results: a repeat of the same code moved the score, a gain was "almost certainly
noise", and two kept edits turned out to do nothing in the code.

## Part 2: deciding during the loop

### Method

The [analysis plan](../bench/ANALYSIS_PLAN.md) was committed before the final runs. Six rules see the same kinds of edits:

- **Simulated scores:** normal noise with SD 1 and known effects.
- **Trained scores:** a small NumPy network on scikit-learn's 8x8 digits, trained 1,500 times for each of
  32 combinations of five edits (48,000 training runs). Unchanged, it scores 92.3% on average, and the
  score moves by 1.7 points (SD) between seeds. Loops draw their scores from these saved runs.
- **A no-effect edit** is simply another run of the same recipe, so its true effect is exactly zero.
- **After each loop,** a sealed check compares the final code with the baseline on new runs and a separate split.

Gains are in SDs of the unchanged code. The ± values are standard errors of the replay.

**The gate.** Run both versions 5 times with new seeds. Compute a one-sided Welch t-test. Keep if p is at or below half of
alpha; discard if p is above 0.5; otherwise run 5 more of each and test all 10 against the same level. Half of
alpha, because there are two chances to pass. If alpha is shared by a whole loop, it is also divided by the
number of edits.

![False keeps, missed improvements and training runs for each rule](results.png)

### One edit at a time

Share of edits kept, simulated scores:

| Rule | no effect | +0.25 SD | +0.5 SD | +1 SD | +1.5 SD | +2 SD | runs per no-effect edit |
|---|---:|---:|---:|---:|---:|---:|---:|
| keep-if-better | 49.6% | 57.0% | 63.8% | 76.2% | 85.6% | 92.4% | 1.0 |
| 2-SD margin | 4.3% | 7.5% | 10.4% | 20.4% | 35.0% | 51.9% | 1.0 |
| plain Welch | 4.6% | 9.1% | 16.9% | 40.6% | 68.0% | 88.1% | 5.0 |
| noopgate 5% | 4.1% | 9.7% | 21.5% | 59.2% | 89.5% | 98.9% | 14.7 |
| noopgate 1% | 0.8% | 2.4% | 6.8% | 30.6% | 68.1% | 92.8% | 15.0 |
| noopgate loop 5% | 0.1% | 0.2% | 1.0% | 8.2% | 31.9% | 67.6% | 15.0 |

Trained scores. The two harmful edits should never be kept:

| Rule | no effect | momentum (+0.51 SD) | wider (+0.84 SD) | longer (+1.56 SD) | lower rate (-0.46 SD) | bigger batch (-0.67 SD) | runs per no-effect edit |
|---|---:|---:|---:|---:|---:|---:|---:|
| keep-if-better | 47.1% | 63.6% | 75.3% | 92.8% | 32.5% | 29.4% | 1.0 |
| 2-SD margin | 2.1% | 6.3% | 9.3% | 36.7% | 0.6% | 0.3% | 1.0 |
| plain Welch | 4.5% | 18.1% | 42.8% | 90.2% | 0.6% | 0.3% | 5.0 |
| noopgate 5% | 3.5% | 23.8% | 61.8% | 99.3% | 0.2% | 0.1% | 14.9 |
| noopgate 1% | 0.6% | 7.3% | 29.8% | 92.8% | 0.0% | 0.0% | 15.1 |
| noopgate loop 5% | 0.1% | 0.9% | 7.2% | 62.7% | 0.0% | 0.0% | 15.1 |

### Fifty edits that do nothing

Simulated scores:

| Rule | false keeps in 50 edits | loops with at least one | gain reported (SD), truth 0 | loops with a false sealed claim | runs in the loop |
|---|---:|---:|---:|---:|---:|
| keep-if-better | 3.50 ± 0.04 | 98.0% | 2.21 ± 0.02 | 5.1% | 50 |
| 2-SD margin | 0.68 ± 0.01 | 65.5% | 1.49 ± 0.03 | 3.6% | 50 |
| plain Welch | 0.46 ± 0.01 | 44.0% | 0.52 ± 0.01 | 2.4% | 250 |
| noopgate 5% | 1.96 ± 0.03 | 86.4% | 2.30 ± 0.04 | 4.2% | 739 |
| noopgate 1% | 0.40 ± 0.01 | 33.1% | 0.54 ± 0.02 | 1.4% | 747 |
| noopgate loop 5% | 0.02 ± 0.00 | 2.4% | 0.04 ± 0.01 | 0.1% | 750 |

Trained scores:

| Rule | false keeps in 50 edits | loops with at least one | gain reported (SD), truth 0 | loops with a false sealed claim | runs in the loop |
|---|---:|---:|---:|---:|---:|
| keep-if-better | 2.92 ± 0.03 | 96.9% | 1.63 ± 0.02 | 4.5% | 50 |
| 2-SD margin | 0.37 ± 0.01 | 36.0% | 0.59 ± 0.02 | 0.9% | 50 |
| plain Welch | 0.43 ± 0.01 | 41.4% | 0.42 ± 0.01 | 2.5% | 250 |
| noopgate 5% | 1.67 ± 0.03 | 81.0% | 1.76 ± 0.03 | 4.3% | 745 |
| noopgate 1% | 0.30 ± 0.01 | 25.9% | 0.35 ± 0.02 | 0.9% | 753 |
| noopgate loop 5% | 0.02 ± 0.00 | 1.7% | 0.02 ± 0.00 | 0.2% | 753 |

Why does keep-if-better make only about 3 false keeps, and not 25? One lucky score raises the bar for every later
edit. With pure noise, the expected number of new records in 50 tries is 1/2 + 1/3 + ... + 1/51, about 3.5. The same
bar also blocks real improvements, as the next tables show.

### A loop with some real edits

Simulated scores, 40 no-effect edits and 10 real ones:

| Rule | true gain (SD) | gain reported (SD) | real improvements kept, of 5 | harmful edits kept, of 5 | no-effect edits kept | runs in the loop |
|---|---:|---:|---:|---:|---:|---:|
| keep-if-better | 1.78 ± 0.03 | 3.87 ± 0.04 | 1.47 ± 0.02 | 0.14 ± 0.01 | 3.70 ± 0.04 | 50 |
| 2-SD margin | 0.69 ± 0.02 | 2.24 ± 0.03 | 0.47 ± 0.01 | 0.01 ± 0.00 | 0.47 ± 0.01 | 50 |
| plain Welch | 1.93 ± 0.02 | 2.46 ± 0.03 | 1.25 ± 0.02 | 0.00 ± 0.00 | 0.38 ± 0.01 | 250 |
| noopgate 5% | 3.36 ± 0.02 | 6.15 ± 0.05 | 2.60 ± 0.02 | 0.01 ± 0.00 | 1.58 ± 0.03 | 726 |
| noopgate 1% | 2.53 ± 0.02 | 3.59 ± 0.04 | 1.66 ± 0.02 | 0.00 ± 0.00 | 0.32 ± 0.01 | 741 |
| noopgate loop 5% | 1.52 ± 0.02 | 1.86 ± 0.03 | 0.85 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.00 | 749 |

Trained scores, 35 no-effect edits and 5 real ones:

| Rule | true gain (SD) | gain reported (SD) | real improvements kept, of 3 | harmful edits kept, of 2 | no-effect edits kept | runs in the loop |
|---|---:|---:|---:|---:|---:|---:|
| keep-if-better | 1.08 ± 0.02 | 2.22 ± 0.03 | 0.99 ± 0.02 | 0.07 ± 0.01 | 2.96 ± 0.04 | 40 |
| 2-SD margin | 0.42 ± 0.02 | 0.90 ± 0.02 | 0.30 ± 0.01 | 0.00 ± 0.00 | 0.20 ± 0.01 | 40 |
| plain Welch | 1.36 ± 0.01 | 1.64 ± 0.02 | 1.07 ± 0.01 | 0.00 ± 0.00 | 0.39 ± 0.01 | 200 |
| noopgate 5% | 1.78 ± 0.01 | 3.05 ± 0.03 | 1.70 ± 0.01 | 0.00 ± 0.00 | 1.24 ± 0.02 | 594 |
| noopgate 1% | 1.55 ± 0.01 | 1.95 ± 0.02 | 1.21 ± 0.01 | 0.00 ± 0.00 | 0.22 ± 0.01 | 603 |
| noopgate loop 5% | 1.09 ± 0.02 | 1.22 ± 0.02 | 0.74 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.00 | 607 |

The gate at 5% ends with the largest true gain, 1.78 SD against 1.08 SD for keep-if-better, but it costs 15 times the
runs, and its own scores still overstate the gain. We did not test what keep-if-better reaches with the same number
of runs.

### How many runs does a real gain need?

Runs of **each** version for an 80% chance to find a gain with one Welch test, assuming normal noise:

| True gain | alpha 0.05 | alpha 0.01 | alpha 0.001 |
|---|---:|---:|---:|
| 0.25 SD | 199 | 323 | 498 |
| 0.5 SD | 51 | 82 | 127 |
| 1 SD | 14 | 22 | 34 |
| 1.5 SD | 7 | 11 | 17 |
| 2 SD | 4 | 7 | 11 |

### Predictions against results

| Prediction | Result (simulated / trained) | Held? |
|---|---:|---|
| 1. keep-if-better keeps about half (45 to 55%) of no-effect edits | 49.6% / 47.1% | yes |
| 2. noopgate 5% keeps at most 6% | 4.1% / 3.5% | yes |
| 3a. noopgate 5% makes a false keep in most 50-edit loops | 86.4% / 81.0% | yes |
| 3b. noopgate loop 5% does so in at most 6% | 2.4% / 1.7% | yes |
| 4. false sealed claims in at most 6%, for every rule (worst rule shown) | 5.1% / 4.5% | yes |
| 5. noopgate 5% costs at least 10 times the runs | 14.8x / 14.9x | yes |
| 6. noopgate loop 5% misses more than half of 1-SD improvements (simulated) | 91.8% | yes |

All held. Most of them follow from the design of the tests, so this is a check of the code more than a discovery.

## Failures and corrections

- **First network settings were too weak.** The first version of the example reached about 72% accuracy with an
  SD of 8.3 points, because it was barely trained. The settings were changed before the plan was committed.
- **An intact log was reported as changed.** The gate stores its results under the numbers 5 and 10. They sort
  differently once JSON turns them into text, so the check of the log failed. The first full run of the example
  found this; the unit tests had not. It is fixed and has a test. The benchmark does not use the log.
- **A crash of the old code was logged as a discard of the new code.** This would have blamed the wrong version.
  It now stops with an error, and has a test.
- **Our audit loops are not independent.** All loops of a task share the start version and the ten audit seeds, so an
  unlucky start score affects all of them. On digits the ten seeds gave 82% of the claim, the 100 further seeds 63%.
  The 100 seeds are the better number.
- **The first public screen looked empty.** We cloned too fast, GitHub refused, and the script counted refusals as
  "no log". It was rerun slowly, and failures are now counted as failures.
- **The public audits have not been run.** Their code was read at every audited version and only
  trains models. The sandbox has only been tried with a test file of our own, `audits/check_sandbox.py`.

## Limits

- Three small tasks, chosen by us. The shares differ so much between them that an average over tasks means little.
- Small models, small data, CPU training. Large models add noise from GPUs that is not covered.
- Our loops are scripted. A real agent reacts to results and proposes other edits.
- An audit reruns the code on our hardware. Loops with a time budget do a different number of steps here.
- New seeds test the training luck. They do not test whether the loop overfitted its validation set.
- The t-tests are approximate when a few runs collapse. The number of seeds that improved is shown for that reason.
- The mix of helpful, harmful and no-effect edits is an assumption. Other mixes give other shares.
- Other public tools that gate research loops were not run. Nothing here says noopgate is better than them.

## Reproduce

```bash
pip install -e ".[bench,test]"
python bench/make_pools.py && python bench/evaluate.py simulated && python bench/evaluate.py trained
python bench/check_verdicts.py && python bench/audit_known.py
python bench/own_loops.py digits && python bench/own_loops.py table
python bench/own_loops.py text        # needs PyTorch
python bench/own_analysis.py && python bench/report.py
```

The saved files in `bench/results/` are enough to rebuild this report without training again.
