"""The accept rules under test. All see scores only through `draw(version)`: one fresh run each.

`start` prepares the incumbent, `offer` returns True to keep the new version, and `reported` is the gain
over the baseline that a loop using this rule would announce from its own scores.
"""
from statistics import fmean, stdev

from noopgate import Gate, welch_p


class KeepIfBetter:
    """One run. Keep if it beats the best score so far. What most published loops do."""

    def start(self, draw, version):
        self.first = self.best = draw(version)

    def offer(self, draw, incumbent, candidate):
        score = draw(candidate)
        if score <= self.best:
            return False
        self.best = score
        return True

    def reported(self):
        return self.best - self.first


class Margin(KeepIfBetter):
    """One run, but it must beat the best score by 2 SDs. The SD comes from 10 runs of the baseline."""

    def start(self, draw, version):
        scores = [draw(version) for _ in range(10)]
        self.first = self.best = fmean(scores)
        self.margin = 2 * stdev(scores)

    def offer(self, draw, incumbent, candidate):
        score = draw(candidate)
        if score <= self.best + self.margin:
            return False
        self.best = score
        return True


class PlainWelch:
    """Five runs of the candidate against the five stored runs of the incumbent, p <= 0.05."""

    def start(self, draw, version):
        self.scores = [draw(version) for _ in range(5)]
        self.first = fmean(self.scores)

    def offer(self, draw, incumbent, candidate):
        scores = [draw(candidate) for _ in range(5)]
        if welch_p(scores, self.scores) > 0.05:
            return False
        self.scores = scores
        return True

    def reported(self):
        return fmean(self.scores) - self.first


class NoopGate:
    """This package: the shipped Gate, with fresh runs of both versions for every decision."""

    def __init__(self, **settings):
        self.gate = Gate(**settings)
        self.total = 0.0

    def start(self, draw, version):
        for _ in range(10):  # the noise measurement; it informs people, never the decision
            draw(version)

    def offer(self, draw, incumbent, candidate):
        verdict, _, _ = self.gate.decide(lambda: draw(candidate), lambda: draw(incumbent))
        if verdict.action != "keep":
            return False
        self.total += verdict.gain
        return True

    def reported(self):
        return self.total


def rules(edits):
    """Name -> a function that makes a fresh rule, for a loop of `edits` edits."""
    return {
        "keep-if-better": KeepIfBetter,
        "2-SD margin": Margin,
        "plain Welch": PlainWelch,
        "noopgate 5%": lambda: NoopGate(alpha=0.05),
        "noopgate 1%": lambda: NoopGate(alpha=0.01),
        "noopgate loop 5%": lambda: NoopGate(alpha=0.05, max_decisions=edits),
    }
