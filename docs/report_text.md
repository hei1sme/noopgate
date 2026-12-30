# Do the improvements a research loop keeps survive a second look?

*Technical report for noopgate 0.1.0. Built by `bench/report.py` from the files in `bench/results/` and `audits/`. The words
are in `docs/report_text.md`; edit those, not this file.*

## Questions

1. **After the loop:** when a finished research loop is run again with new seeds, what share of its kept changes
   holds up, and does the claimed gain shrink?
2. **During the loop:** how many no-effect changes does a keep-if-better loop accept, and what does it cost to
   bring that number down?

## Short answers

1. It depends on how large the gains are next to the seed noise.
   **Five loops published by others:** of {pub_n} kept changes, {pub_held} held up on ten new seeds, {pub_not} did not, and for {pub_unclear} there was not
   enough evidence. The gain of the whole loop did **not** shrink much in any of them: we measured {pub_low} to {pub_high} of the claim.
   The changes without support were nearly all small ones.
   **Our own small loops:** here the share of kept changes that
   **held up on ten new seeds was {digits_held} (digits), {table_held} (table) and {text_held} (text)**. On digits and table the typical kept
   change claimed about a third of an SD, and with 100 further seeds the loops had really gained {digits_true_ratio} and {table_true_ratio} of what
   they claimed. On text the typical change claimed {text_step} SD, and {text_ratio} of the gain was still there on the ten audit seeds. We had
   predicted that fewer than half would hold up in every task; for text that was wrong.
2. Keep-if-better kept **{t_naive_keeps} useless edits in a loop of 50** (scores from real training runs). Testing each edit at the usual 5%
   level only lowered that to {t_gate5_keeps}, for {t_gate5_times} times the training runs. A 1% level gave {t_gate1_keeps}, and 5% shared by the
   whole loop gave {t_gateloop_keeps}, but that last rule missed most real gains.

Five loops from four repositories say nothing about how often published loops hold up in general. They were the ones we could
rerun, their authors keep careful logs, and all four repositories discuss noise. Our own loops are scripted, with small steps.

![Verdicts for the changes that our own loops and five public loops kept](audit.png)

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

### Five public loops

We listed 1,393 repositories with a permissive licence that mention autoresearch. Only 26 have a log in which at
least 4 kept rows name a commit that still exists. The [plan](../audits/PLAN.md) gives the rule and the reason for every
exclusion. Four repositories were audited, all under the MIT licence, at fixed commits:
[autoresearch-ladder](https://github.com/PraljakReps/autoresearch-ladder) (two loops on CIFAR-100 images),
[autoresearch-cpu](https://github.com/surya0901/autoresearch-cpu) (a small language model),
[logbook-autoresearch-and-micrograd](https://github.com/scott-goodfire/logbook-autoresearch-and-micrograd) (a tiny network on toy data) and
[mnist-autoresearch](https://github.com/andrewromewo/mnist-autoresearch) (digits with 1,000 labels). We made {pub_runs} runs and none failed.
The authors were not contacted and have not checked these results. One more eligible repository, lfiaschi/bayesian-autoresearcher,
turned up late in the search and is not audited.

{public_table}

**The whole-loop gains hold on new seeds.** In no loop did the measured gain shrink by more than about 5%, unlike on
our own digits and table tasks. The plan holds no prediction for these loops.

**What the authors say about their own results:**

- **mnist-autoresearch** notes that its two rotation edits were "a no-op on noise": the setting never reaches the
  images. The audit saw no gain for either, without being told: one did not hold up, one lacks evidence. The
  author credits label smoothing as a real gain; here only 2 of 10 seeds got better, which leaves it open.
- **micrograd** calls its gradient clipping gain "almost certainly noise" and warns that the result depends strongly on
  the seed. Both fit what we saw. The author trusts the shrinking from the first network to the smallest one, and calls the middle
  size borderline. Here the middle size held up, and the last step added no clear gain: the smallest network failed to
  train properly on one of our ten seeds, and on the other nine it scored about the same as the middle one.
- **autoresearch-cpu** calls its last step, a third layer, "probably real, not certain", and says that results depend on
  the machine. Here the step showed no gain. Our runs were probably slower (see below), and a deeper model needs more
  time, so this does not show that the step was wrong on the author's machine.
- **autoresearch-ladder** sets a noise threshold of 0.005 in its rules. Its one undecided change, normalizing the
  images, claimed {ladder_l3_7_claimed} and gave {ladder_l3_7_gain}.

**One lucky score can hide in a good chain.** In ladder level 3, wider layers claimed {ladder_l3_5_claimed} and gave {ladder_l3_5_gain} here, and the
next step claimed {ladder_l3_6_claimed} and gave {ladder_l3_6_gain}. Both held up, and together they give slightly more than was claimed. A lucky score
in the middle would explain this, but so might a difference between the machines. "Held up" means above zero, not that the claimed size is right.

**Large claims held, small ones often did not.** Of the {pub_big} changes that claimed at least one SD of the seed noise, {pub_big_held} held up;
of the {pub_small} that claimed less, {pub_small_held} did. We added this split after seeing the results, so it is a description and not a test.

Every kept change:

{public_changes}

**The machines were different.** Each audit compares versions on the same machine, but the claims come from others:

| Loop | author's machine | ours | what limits a run |
|---|---|---|---|
| autoresearch-ladder | NVIDIA A40 | RTX 4060 Laptop, 8 GB | up to 50 epochs |
| autoresearch-cpu | 2-core cloud machine | Core Ultra 7 155H, four runs at a time | 120 seconds |
| autoresearch-and-micrograd | not stated, CPU | Core Ultra 7 155H, four runs at a time | 30 seconds |
| mnist-autoresearch | DGX Spark (GB10) | RTX 4060 Laptop, 8 GB | 30 seconds |

With a time limit, a slower machine trains for fewer steps. For autoresearch-cpu this matters: the first version
scores {cpu_start} bits per byte here and 2.98 in the author's log (lower is better). So our runs probably did fewer steps.
Starting from a worse score leaves more room to improve, so its {pub_high} is no sign that the author claimed too little.

**A mistake of ours:** a GPU test was still running when the autoresearch-cpu audit began, and its first eight runs have clearly
worse scores. They belong to the first two seeds. Without those seeds the five verdicts are {cpu_same}, and the
whole gain is {cpu_later_gain} ({cpu_later_low} to {cpu_later_high}) instead of {cpu_lm_gain}. The table keeps all ten seeds, as planned.
The level 2 audit ran on the GPU during the rest of this audit, which may have cost it a little time too.

**Reading limits.** The two ladder loops overlap: level 3 passes through the exact end version of level 2, so
they are not two independent loops. The ladder loops also choose by test accuracy, so new seeds cannot show whether they
fitted the test images. Every loop starts from a simple first version, where large gains are easy to find.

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
- **We disturbed one of our own audits.** A GPU test overlapped with the start of the autoresearch-cpu audit and slowed its first
  eight runs. The result without them is given above.

## Limits

- Three small tasks, chosen by us. The shares differ so much between them that an average over tasks means little.
- Small models, small data, CPU training. Large models add noise from GPUs that is not covered.
- Our loops are scripted. A real agent reacts to results and proposes other edits.
- An audit reruns the code on our hardware. Loops with a time budget do a different number of steps here.
- Five public loops is a small and special group. Only loops with a clean log, a seed, public data and short runs could
  be audited, and the shares above should not be used for other loops.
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

The public loops run other people's code, so read `audits/fetch.sh` and `audits/sandbox.sh` first. They need Linux and a
Python environment with PyTorch and torchvision. An audit skips runs that are already saved, so delete its `runs.jsonl` to run it again:

```bash
export AUDIT_ENV=/path/to/environment AUDIT_DATA=$PWD/audits/data
bash audits/fetch.sh                  # fixed commits and the data sets
noopgate -C audits/micrograd audit    # also cpu-lm, ladder-l2, ladder-l3 and mnist
```

The saved files in `bench/results/` and `audits/` are enough to rebuild this report without training again.
