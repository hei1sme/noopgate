"""The keep / discard / run-more decision."""
from dataclasses import dataclass

import numpy as np

from .stats import welch_p


@dataclass(frozen=True)
class Verdict:
    action: str  # "keep", "discard" or "more"
    p: float
    gain: float
    level: float  # the p value had to be at or below this to keep
    runs: int  # runs of each version used so far
    reason: str


@dataclass(frozen=True)
class Gate:
    """Decide whether a change is better, looking at the data once per entry in `looks`.

    looks          runs of each version at each look, for example 5 and then 10
    alpha          accepted chance of keeping a change that does nothing
    max_decisions  None: alpha is the chance for EACH decision, so false keeps add up over a loop.
                   A number: alpha is the chance of ANY false keep in the first `max_decisions`
                   decisions (Bonferroni). Much stricter, so more real gains are missed.
    give_up        stop early at a look when p is above this. Stopping early to discard cannot
                   create false keeps; it only saves runs.
    """

    looks: tuple = (5, 10)
    alpha: float = 0.05
    max_decisions: int | None = None
    give_up: float = 0.5

    def __post_init__(self):
        looks = tuple(self.looks)
        if not looks or looks[0] < 2 or list(looks) != sorted(set(looks)):
            raise ValueError("looks must be increasing run counts, starting at 2 or more")
        if not 0 < self.alpha < 0.5 or not self.alpha <= self.give_up <= 1:
            raise ValueError("need 0 < alpha < 0.5 and alpha <= give_up <= 1")
        if self.max_decisions is not None and self.max_decisions < 1:
            raise ValueError("max_decisions must be at least 1")
        object.__setattr__(self, "looks", looks)

    @property
    def level(self):
        """The p value needed at each look. Splitting alpha pays for looking more than once."""
        return self.alpha / len(self.looks) / (self.max_decisions or 1)

    def judge(self, candidate, incumbent):
        """Judge the scores collected so far. Higher scores are better."""
        k = len(candidate)
        if k != len(incumbent) or k not in self.looks:
            raise ValueError(f"judge only at the planned looks {self.looks}, with equal runs of each version")
        p = welch_p(candidate, incumbent)
        gain = float(np.mean(candidate) - np.mean(incumbent))
        if p <= self.level:
            action, reason = "keep", "better than the noise explains"
        elif k == self.looks[-1]:
            action, reason = "discard", "not shown to be better after all planned runs"
        elif p > self.give_up:
            action, reason = "discard", "does not look better, so more runs are not worth it"
        else:
            action, reason = "more", "promising but not shown yet"
        return Verdict(action, p, gain, self.level, k, reason)

    def decide(self, run_candidate, run_incumbent):
        """Call the two functions for fresh scores until there is a verdict.

        Returns (verdict, candidate scores, incumbent scores). The two versions take turns, and the
        order flips each time, so slow drift of the machine affects both equally.
        """
        candidate, incumbent = [], []
        for look in self.looks:
            while len(candidate) < look:
                if len(candidate) % 2:
                    candidate.append(run_candidate())
                    incumbent.append(run_incumbent())
                else:
                    incumbent.append(run_incumbent())
                    candidate.append(run_candidate())
            verdict = self.judge(candidate, incumbent)
            if verdict.action != "more":
                break
        return verdict, candidate, incumbent
