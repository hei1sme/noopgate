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
   **held up on ten new seeds was {digits_held} (digits), {table_held} (table) and {text_held} (text)**. On digits and table the typical kept
   change claimed about a third of an SD, and with 100 further seeds the loops had really gained {digits_true_ratio} and {table_true_ratio} of what
   they claimed. On text the typical change claimed {text_step} SD, and {text_ratio} of the gain was still there on the ten audit seeds. We had
   predicted that fewer than half would hold up in every task; for text that was wrong.
2. Keep-if-better kept **{t_naive_keeps} useless edits in a loop of 50** (scores from real training runs). Testing each edit at the usual 5%
   level only lowered that to {t_gate5_keeps}, for {t_gate5_times} times the training runs. A 1% level gave {t_gate1_keeps}, and 5% shared by the
   whole loop gave {t_gateloop_keeps}, but that last rule missed most real gains.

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

We audited {known_loops} simulated loops whose scores were drawn from real training runs, so the true effect of every
change was known. {known_useless} of the changes these loops kept did nothing. On average the loops claimed a gain of {known_claimed} SD;
the truth was {known_true} SD, and the audit measured {known_measured} SD. {known_wrong} of the loops got a wrong "held up".

{known_table}

With normal noise, over 30 settings, the worst share of loops with a wrong "held up" was {worst_held}, and with a wrong
"did not hold up" {worst_not}.

### Our own loops

Three small tasks: digits (NumPy network), table (boosted trees on 442 patients), text (tiny character
transformer). Each loop tries 25 or 26 single-setting edits once, in random order, with one fixed training seed.
Ranges are 95% intervals from resampling whole loops. They are too narrow, because the loops of a task share the
audit seeds and the list of edits.

{own_table}

{shrink_table}

Five edits per list only change the random stream, so they cannot help. The loops kept {planted_kept} of these; {planted_held}
of them "held up". Comparing the same version with itself gave p <= 0.05 in {same_small} of {same_n} checks ({same_pct}; about 5% is expected).

**Why is text so different?** The last column gives the likely reason. It was added after seeing the results, so it is
an explanation and not a tested prediction. The tiny transformer is far from well tuned, so many edits bring gains
that are several times larger than the seed noise, and one run is enough to see them. On the other two tasks the
kept steps are smaller than the noise. With three tasks this cannot be more than a suggestion.

### What is behind "not enough evidence"?

For the two cheap tasks, 100 further seeds show what the changes really do ("helps" or "harms" when the 95%
interval excludes zero):

{really_table}

So "not enough evidence" often hides a small real gain: {digits_unclear_helps} of {digits_unclear} such changes on digits help. Ten seeds are too few
for them. Calling all of these changes fake would be wrong.

### Predictions against results

{audit_predictions}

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
- **Trained scores:** a small NumPy network on scikit-learn's 8x8 digits, trained {pool_runs} times for each of
  32 combinations of five edits ({all_runs} training runs). Unchanged, it scores {base_mean} on average, and the
  score moves by {base_sd} points (SD) between seeds. Loops draw their scores from these saved runs.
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

{single_simulated}

Trained scores. The two harmful edits should never be kept:

{single_trained}

### Fifty edits that do nothing

Simulated scores:

{noop_simulated}

Trained scores:

{noop_trained}

Why does keep-if-better make only about 3 false keeps, and not 25? One lucky score raises the bar for every later
edit. With pure noise, the expected number of new records in 50 tries is 1/2 + 1/3 + ... + 1/51, about 3.5. The same
bar also blocks real improvements, as the next tables show.

### A loop with some real edits

Simulated scores, 40 no-effect edits and 10 real ones:

{mixed_simulated}

Trained scores, 35 no-effect edits and 5 real ones:

{mixed_trained}

The gate at 5% ends with the largest true gain, {t_gate5_true} SD against {t_naive_true} SD for keep-if-better, but it costs {t_gate5_times} times the
runs, and its own scores still overstate the gain. We did not test what keep-if-better reaches with the same number
of runs.

### How many runs does a real gain need?

Runs of **each** version for an 80% chance to find a gain with one Welch test, assuming normal noise:

{cost_table}

### Predictions against results

{predictions}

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
  unlucky start score affects all of them. On digits the ten seeds gave {digits_ratio} of the claim, the 100 further seeds {digits_true_ratio}.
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
