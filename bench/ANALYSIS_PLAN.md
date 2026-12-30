# Analysis plan

Written and committed before the final runs. Changes after that are listed at the end, with reasons.

## Research question

**How many no-effect changes does a keep-if-better research loop accept, and what does it cost to bring
that number down?**

"Cost" means two things: extra training runs, and real improvements that are missed.

## Rules compared

| Rule | Runs per edit | Keeps the edit when |
|---|---|---|
| keep-if-better | 1 | the score beats the best score so far |
| 2-SD margin | 1 | the score beats the best score by 2 SDs, with the SD taken from 10 baseline runs |
| plain Welch | 5 | one-sided Welch p <= 0.05 against the incumbent's 5 stored runs |
| noopgate 5% | 10 to 20 | Welch at 5 and then 10 fresh runs of each version, alpha 0.05 per edit |
| noopgate 1% | 10 to 20 | the same with alpha 0.01 per edit |
| noopgate loop 5% | 10 to 20 | the same with alpha 0.05 shared by all edits of the loop |

The noopgate rows call the shipped `Gate` class. Its settings were chosen before any result was seen.

## Data

1. **Simulated.** Normal noise, SD 1. Edit effects are known exactly and add up.
2. **Trained.** A small neural network (NumPy, CPU) on scikit-learn's 8x8 digits. Five edits, all 32
   combinations, 1,500 seeds each. Scores in a loop are drawn with replacement from these pools. A
   no-effect edit is a new draw from the same pool, so its true effect is exactly zero. The size of the
   real edits is not set by hand: it is the difference between pool means, reported with the results.

The five edits were picked in a calibration on seeds from 900000 up, which the pools do not use.

## Measurements

Single decisions (20,000 per rule and effect size), right after the rule's normal start:

- share kept when the edit does nothing (**false keep rate**, main outcome 1);
- share kept for each real effect; runs used.

Loops (2,000 per rule):

- **No-effect loop:** 50 edits, none does anything. Main outcome 2: the average number of false keeps.
  Main outcome 3: the gain the loop reports from its own scores, in SDs (the truth is 0).
- **Mixed loop:** simulated, 40 no-effect edits and 10 real ones (+0.5, +0.5, +1, +1, +2 SD and their
  negatives); trained, 35 no-effect edits and the five real ones. Random order, each proposed once.
  True final gain, reported gain, real improvements kept, harmful edits kept, runs.
- **Sealed check** after every loop that kept something: 10 new runs of the final code against 10 of the
  baseline on the sealed split, Welch p <= 0.05. Outcome: share of loops that claim a gain that is not
  there. The true sealed gain is the difference of the pool means on the sealed split.

Every number is reported with its standard error, which covers the replay and not the choice of model,
data set or edits. Nothing is dropped. No outcome decides whether the results are reported.

## Predictions

1. keep-if-better keeps about half of no-effect edits in a single decision.
2. noopgate 5% keeps at most 6% of them, on both data sources.
3. In a 50-edit no-effect loop, noopgate 5% still makes at least one false keep in most loops, and
   noopgate loop 5% does so in at most 6% of loops.
4. The sealed check claims a false gain in at most 6% of no-effect loops, whichever rule ran before it.
5. noopgate 5% uses at least 10 times the runs of keep-if-better.
6. noopgate loop 5% misses more than half of the 1-SD improvements.

## Changes after the plan was committed

None.
