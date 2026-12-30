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
   **Five loops published by others:** of 29 kept changes, 22 held up on ten new seeds, 1 did not, and for 6 there was not
   enough evidence. The gain of the whole loop did **not** shrink much in any of them: we measured 95% to 132% of the claim.
   The changes without support were nearly all small ones.
   **Our own small loops:** here the share of kept changes that
   **held up on ten new seeds was 27% (digits), 32% (table) and 76% (text)**. On digits and table the typical kept
   change claimed about a third of an SD, and with 100 further seeds the loops had really gained 63% and 53% of what
   they claimed. On text the typical change claimed 4.0 SD, and 96% of the gain was still there on the ten audit seeds. We had
   predicted that fewer than half would hold up in every task; for text that was wrong.
2. Keep-if-better kept **2.92 useless edits in a loop of 50** (scores from real training runs). Testing each edit at the usual 5%
   level only lowered that to 1.67, for 15 times the training runs. A 1% level gave 0.30, and 5% shared by the
   whole loop gave 0.02, but that last rule missed most real gains.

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

### Five public loops

We listed 1,393 repositories with a permissive licence that mention autoresearch. Only 26 have a log in which at
least 4 kept rows name a commit that still exists. The [plan](../audits/PLAN.md) gives the rule and the reason for every
exclusion. Four repositories were audited, all under the MIT licence, at fixed commits:
[autoresearch-ladder](https://github.com/PraljakReps/autoresearch-ladder) (two loops on CIFAR-100 images),
[autoresearch-cpu](https://github.com/surya0901/autoresearch-cpu) (a small language model),
[logbook-autoresearch-and-micrograd](https://github.com/scott-goodfire/logbook-autoresearch-and-micrograd) (a tiny network on toy data) and
[mnist-autoresearch](https://github.com/andrewromewo/mnist-autoresearch) (digits with 1,000 labels). We made 368 runs and none failed.
The authors were not contacted and have not checked these results. One more eligible repository, lfiaschi/bayesian-autoresearcher,
turned up late in the search and is not audited.

| Loop | kept changes | held up | did not hold up | not enough evidence | failed runs | gain claimed by the loop | gain on 10 new seeds (95%) | share of the claim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| autoresearch-ladder, level 2 | 5 | 5 | 0 | 0 | 0 | 0.258 test accuracy | 0.245 (0.241 to 0.249) | 95% |
| autoresearch-ladder, level 3 | 8 | 7 | 0 | 1 | 0 | 0.557 test accuracy | 0.550 (0.545 to 0.555) | 99% |
| autoresearch-cpu | 5 | 4 | 0 | 1 | 0 | 0.736 bits per byte | 0.970 (0.849 to 1.091) | 132% |
| autoresearch-and-micrograd | 4 | 2 | 0 | 2 | 0 | 0.148 hinge loss | 0.172 (0.133 to 0.211) | 116% |
| mnist-autoresearch | 7 | 4 | 1 | 2 | 0 | 0.051 error rate | 0.050 (0.046 to 0.053) | 98% |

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
  images, claimed +0.0097 and gave +0.0023.

**One lucky score can hide in a good chain.** In ladder level 3, wider layers claimed +0.0554 and gave +0.0316 here, and the
next step claimed +0.0109 and gave +0.0403. Both held up, and together they give slightly more than was claimed. A lucky score
in the middle would explain this, but so might a difference between the machines. "Held up" means above zero, not that the claimed size is right.

**Large claims held, small ones often did not.** Of the 18 changes that claimed at least one SD of the seed noise, 17 held up;
of the 11 that claimed less, 5 did. We added this split after seeing the results, so it is a description and not a test.

Every kept change:

| Kept change | claimed gain | claim in SDs of the seed noise | gain on 10 new seeds (95%) | seeds better | verdict |
|---|---:|---:|---:|---:|---:|
| autoresearch-ladder, level 2: hidden 16->256 | +0.1386 | 29.8 | +0.1231 (+0.1190 to +0.1272) | 10 of 10 | held up |
| autoresearch-ladder, level 2: max_epochs 2->50 | +0.0579 | 13.2 | +0.0738 (+0.0692 to +0.0784) | 10 of 10 | held up |
| autoresearch-ladder, level 2: hidden 256->512 | +0.0183 | 3.6 | +0.0136 (+0.0084 to +0.0189) | 10 of 10 | held up |
| autoresearch-ladder, level 2: hidden 512->1024 | +0.0041 | 0.9 | +0.0072 (+0.0016 to +0.0127) | 8 of 10 | held up |
| autoresearch-ladder, level 2: lr 1e-3->3e-4 | +0.0388 | 9.9 | +0.0269 (+0.0221 to +0.0317) | 10 of 10 | held up |
| autoresearch-ladder, level 3: hidden_width 16->1024 | +0.1397 | 22.4 | +0.1271 (+0.1226 to +0.1316) | 10 of 10 | held up |
| autoresearch-ladder, level 3: max_epochs 2->50 | +0.1180 | 24.2 | +0.1164 (+0.1121 to +0.1207) | 10 of 10 | held up |
| autoresearch-ladder, level 3: MLP -> SimpleConv | +0.1286 | 29.0 | +0.1278 (+0.1246 to +0.1311) | 10 of 10 | held up |
| autoresearch-ladder, level 3: +BatchNorm2d after each Conv | +0.0682 | 16.6 | +0.0778 (+0.0743 to +0.0813) | 10 of 10 | held up |
| autoresearch-ladder, level 3: wider conv layers | +0.0554 | 8.1 | +0.0316 (+0.0255 to +0.0376) | 10 of 10 | held up |
| autoresearch-ladder, level 3: conv depth 3->4 blocks | +0.0109 | 1.5 | +0.0403 (+0.0327 to +0.0479) | 10 of 10 | held up |
| autoresearch-ladder, level 3: data_normalization none->channel | +0.0097 | 2.4 | +0.0023 (-0.0016 to +0.0062) | 6 of 10 | not enough evidence |
| autoresearch-ladder, level 3: wider conv layers | +0.0263 | 7.5 | +0.0269 (+0.0225 to +0.0313) | 10 of 10 | held up |
| autoresearch-cpu: batch size 32 -> 8 (4x more steps) | +0.4717 | 2.8 | +0.5512 (+0.4923 to +0.6100) | 10 of 10 | held up |
| autoresearch-cpu: learning rate 1e-3 -> 3e-3 | +0.1354 | 1.3 | +0.2701 (+0.1865 to +0.3536) | 10 of 10 | held up |
| autoresearch-cpu: depth 4 -> 2 (2x more steps) | +0.0392 | 0.5 | +0.0609 (+0.0427 to +0.0790) | 10 of 10 | held up |
| autoresearch-cpu: Muon for transformer matrices, AdamW for embeddings | +0.0581 | 1.0 | +0.0971 (+0.0766 to +0.1176) | 10 of 10 | held up |
| autoresearch-cpu: depth 2 -> 3 with Muon | +0.0313 | 0.5 | -0.0090 (-0.0296 to +0.0116) | 4 of 10 | not enough evidence |
| autoresearch-and-micrograd: mini-batch SGD (batch_size=32) | +0.1419 | 3.9 | +0.1514 (+0.1236 to +0.1791) | 10 of 10 | held up |
| autoresearch-and-micrograd: shrink MLP to [8,8,1] (105 params) | +0.0017 | 0.1 | +0.0408 (+0.0069 to +0.0746) | 9 of 10 | held up |
| autoresearch-and-micrograd: shrink MLP to [4,4,1] (37 params) | +0.0046 | 0.1 | -0.0205 (-0.0628 to +0.0218) | 4 of 10 | not enough evidence |
| autoresearch-and-micrograd: per-param gradient clipping at +/-1.0 | +0.0001 | 0.0 | +0.0001 (-0.0031 to +0.0033) | 4 of 10 | not enough evidence |
| mnist-autoresearch: increased CNN width | +0.0088 | 2.6 | +0.0084 (+0.0046 to +0.0122) | 10 of 10 | held up |
| mnist-autoresearch: added BatchNorm after convs | +0.0244 | 10.1 | +0.0225 (+0.0200 to +0.0251) | 10 of 10 | held up |
| mnist-autoresearch: added random rotation (10 degrees) | +0.0004 | 0.4 | -0.0001 (-0.0004 to +0.0002) | 3 of 10 | not enough evidence |
| mnist-autoresearch: increased rotation range to 15 degrees | +0.0002 | 0.2 | -0.0001 (-0.0002 to +0.0000) | 1 of 10 | did not hold up |
| mnist-autoresearch: added third conv layer | +0.0160 | 15.2 | +0.0181 (+0.0171 to +0.0190) | 10 of 10 | held up |
| mnist-autoresearch: widened channels (64-128-256) | +0.0006 | 0.6 | +0.0020 (+0.0013 to +0.0027) | 10 of 10 | held up |
| mnist-autoresearch: label smoothing 0.1 | +0.0004 | 0.3 | -0.0012 (-0.0025 to +0.0001) | 2 of 10 | not enough evidence |

**The machines were different.** Each audit compares versions on the same machine, but the claims come from others:

| Loop | author's machine | ours | what limits a run |
|---|---|---|---|
| autoresearch-ladder | NVIDIA A40 | RTX 4060 Laptop, 8 GB | up to 50 epochs |
| autoresearch-cpu | 2-core cloud machine | Core Ultra 7 155H, four runs at a time | 120 seconds |
| autoresearch-and-micrograd | not stated, CPU | Core Ultra 7 155H, four runs at a time | 30 seconds |
| mnist-autoresearch | DGX Spark (GB10) | RTX 4060 Laptop, 8 GB | 30 seconds |

With a time limit, a slower machine trains for fewer steps. For autoresearch-cpu this matters: the first version
scores 3.27 bits per byte here and 2.98 in the author's log (lower is better). So our runs probably did fewer steps.
Starting from a worse score leaves more room to improve, so its 132% is no sign that the author claimed too little.

**A mistake of ours:** a GPU test was still running when the autoresearch-cpu audit began, and its first eight runs have clearly
worse scores. They belong to the first two seeds. Without those seeds the five verdicts are the same, and the
whole gain is 0.90 (0.88 to 0.92) instead of 0.97. The table keeps all ten seeds, as planned.
The level 2 audit ran on the GPU during the rest of this audit, which may have cost it a little time too.

**Reading limits.** The two ladder loops overlap: level 3 passes through the exact end version of level 2, so
they are not two independent loops. The ladder loops also choose by test accuracy, so new seeds cannot show whether they
fitted the test images. Every loop starts from a simple first version, where large gains are easy to find.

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
