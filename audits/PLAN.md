# Audit plan

Written and committed before any audited loop was run or re-run. Changes after that are listed at the end.

## Question

**When a finished research loop is run again with new seeds, what share of its kept changes holds up, and does
the claimed gain shrink?**

## The test

Every kept version of a loop runs with the same 10 new seeds. A change is the version after it minus the version
before it, seed by seed, so it is tested on top of the code it was really added to.

| Verdict | Rule |
|---|---|
| held up | one-sided paired t-test shows a gain above zero |
| did not hold up | not shown above zero, and the same test shows the gain is below half of what was claimed |
| not enough evidence | neither. This is not proof that the change does nothing |

Both tests use alpha 0.05 with Holm's correction over all kept changes of one loop. The whole loop is also
compared first version against last version, as a gain with a 95% interval. The number of seeds that got better
is shown for each change, because a t-test is weak when a few runs collapse.

## Part 1: loops with a known truth

`bench/audit_known.py` audits keep-if-better loops drawn from saved training runs whose true effects are known.
`bench/check_verdicts.py` does the same with normal noise. Both were run before this plan was written; they test
the method and are not findings about real loops.

## Part 2: our own loops

`bench/own_loops.py`. The loops are **ours and scripted**. The edit lists in `bench/own_tasks.py` were written in
advance by Claude Code; no agent reacts to the results, so this is a model of a research loop, not a sample of
what agents do in public.

- Three tasks: digits (NumPy network, 20 loops), table (boosted trees, 20 loops), text (tiny transformer, 8 loops).
- Each loop has one fixed training seed, tries every edit of its list once in random order, and keeps an edit if
  the score beats the best so far.
- Controls: 5 edits per list only pick another random stream, so their true effect is exactly zero.
- For the two cheap tasks, 100 further seeds per kept version give a close estimate of the truth. They are used
  only to check the verdicts, never to make them.

Outcomes, per task and with 95% intervals from resampling whole loops:

1. share of kept changes per verdict (main outcome);
2. claimed gain and re-measured gain of the whole loop, and their ratio;
3. verdicts for the planted no-effect edits;
4. A/A check: one version against itself, seeds 1 to 5 against 6 to 10. About 5% should reach p <= 0.05;
5. digits and table: what the "not enough evidence" changes really do, judged on the 100 further seeds.

Predictions:

1. In every task, fewer than half of the kept changes hold up.
2. In every task, the re-measured gain is smaller than the claimed gain.
3. At most 3 of the 48 loops have a planted no-effect edit that "held up".
4. In every task, "not enough evidence" is more common than "did not hold up".

## Part 3: public loops

Selected by rule, not by result. On 2026-12-30 GitHub's search listed 1,393 repositories that mention autoresearch
and have an MIT, Apache, BSD, CC0 or Unlicense licence. A loop is eligible when:

1. its log is in the repository and at least 3 kept changes name a commit that still exists;
2. a seed controls the training, and the data is public and needs no account;
3. it runs on Linux with a CPU or one 8 GB GPU, in at most about 10 minutes per run.

| Loop | Decision |
|---|---|
| PraljakReps/autoresearch-ladder, level 2 and level 3 | eligible |
| surya0901/autoresearch-cpu | eligible |
| scott-goodfire/logbook-autoresearch-and-micrograd | eligible |
| cz2014/llm-autoresearch-bandgap | 25 minutes of GPU per run |
| alif-munim/autosae | needs a model behind an account |
| alessoh/ai-distillation | needs about 37 GB of GPU memory |
| rgbussell/hippocampus-autoresearch | one kept change |
| Rhovian/orome, logannye/bellwether, jchacker5/autodecode | need Apple hardware |
| b9check/drone_autoresearch, nzekenov/visnav | score comes from a simulator setup, not from training |
| WAFPlanet/autoresearch, nikogamulin/enf-autoresearch, hjxccc/reflective-autoresearch, zhangyiCristino/researchhelm, zazabap/AutoDFT.jl, alexxhchen-nu/readme-orchestrator | no training seed to renew, or not model training |

One more loop, andrewromewo/mnist-autoresearch, was added by hand. It has no table of commits, but its commit
messages hold the scores, and its author reports that two kept "rotation" changes had no effect in the code. They
serve as a public control that somebody else identified.

The screen has holes. The search returns at most 1,000 results per query, repositories without a licence were left
out, only logs named like results, experiments, runs or ledger on the main branch were read, and 298 repositories
could not be fetched the first time.

The settings are in `audits/*/audit.toml`: 10 new seeds, original order, all files except the edited one taken from
the first version. Third-party code runs through `audits/sandbox.sh`. **This part has not been run yet.**

## Changes after this plan was committed

1. Before the first text loop: the text task trains on the CPU instead of the GPU, because the GPU was busy. The
   model, the edits and the number of loops are unchanged.
2. After the digits and table loops: all loops of a task share the start version and the 10 audit seeds, so their
   measured gains are not independent. The planned intervals for the ratio (outcome 2) ignore this and are too
   narrow. The report therefore leads with the 100 further seeds where they exist.
3. The 298 repositories that could not be fetched were fetched later, more slowly. The complete screen finds 26
   repositories with at least 4 kept rows that name an existing commit, 8 more than before:
   lfiaschi/bayesian-autoresearcher is eligible but has no audit file yet; davisliang/autogolf-mlx needs Apple
   hardware; r33drichards/laya-vision and priyanlc/autoresearch-sft-grpo train on data-center GPUs;
   NatLabRockies/teta-autoresearch-powertrain and xinzhuwang-wxz/Purr-Sight do not ship their data;
   ShahriyarR/code-as-agent-harness-protocol and SumukhaK/sarvam-hourly do not train a model.
4. After all loops: the median claimed step in SDs of the seed noise was added to the analysis, to explain why the
   text task differs. It was not planned. Prediction 1 failed for the text task and is reported as failed.
5. Before any public loop ran: the code of the four repositories was read at every audited version. It only trains
   models; nothing in it contacts other servers except to download the data sets. The two MNIST rotation edits set
   an attribute that the nested subset never reads, which agrees with what their author wrote. `sandbox.sh` now also
   limits memory, time and tasks, copies the version into memory, and hides the GPU unless a loop needs it.
   `check_sandbox.py` tries to break out of it. The seeds, tests and versions are unchanged.
6. Before the public audits: each loop's first and last version ran once on a spare seed (900000) to see that they work.
   The two CPU loops then run four at a time, to save hours. Both train for a fixed number of seconds, so sharing the
   processor can change how many steps fit in. This hits neighbouring versions alike, because they run side by side.
7. Before the ladder and MNIST audits: the time limit per run is 30 minutes instead of 15, because the largest level 3
   version needs more than 5 minutes on this laptop GPU (about 1.5 minutes on the author's A40). No run is cut short.
8. After all public audits (30 and 31 December 2026): 368 runs, none failed, so the sentence "has not been run yet" in part 3
   is out of date. Three things were added after seeing the results, and the report says so: the claimed step in SDs of the
   seed noise, the split of the changes at one SD, and the autoresearch-cpu result without its first two seeds. Those
   seeds hold eight runs that were slowed down by a GPU test of ours that ran at the same time. No run was repeated or left out of the tables.
