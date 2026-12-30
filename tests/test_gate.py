import math

import numpy as np
import pytest
from scipy import stats

from noopgate import Gate, noise_report, welch_p
from noopgate.stats import detectable_gain


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    for n, m, spread in [(5, 5, 1), (3, 10, 4), (12, 4, 0.2)]:
        c, i = rng.normal(0.3, spread, n), rng.normal(0, 1, m)
        assert welch_p(c, i) == pytest.approx(stats.ttest_ind(c, i, equal_var=False, alternative="greater").pvalue)


def test_welch_without_any_spread_counts_splits():
    assert welch_p([2] * 5, [1] * 5) == pytest.approx(1 / math.comb(10, 5))
    assert welch_p([1] * 5, [1] * 5) == 1
    assert welch_p([0] * 5, [1] * 5) == 1


def test_welch_refuses_one_run_and_bad_scores():
    with pytest.raises(ValueError):
        welch_p([1], [0, 0])
    with pytest.raises(ValueError):
        welch_p([1, math.nan], [0, 0])


def test_level_splits_alpha_over_looks_and_decisions():
    assert Gate((5, 10), 0.05).level == pytest.approx(0.025)
    assert Gate((5, 10), 0.05, max_decisions=50).level == pytest.approx(0.0005)


def test_three_answers():
    gate = Gate((3, 6))
    assert gate.judge([9, 9.1, 9.2], [1, 1.1, 1.2]).action == "keep"
    assert gate.judge([1, 1.1, 1.2], [9, 9.1, 9.2]).action == "discard"
    assert gate.judge([1.0, 1.3, 1.5], [1.0, 1.1, 1.2]).action == "more"
    assert gate.judge([1.0, 1.3, 1.5] * 2, [1.0, 1.5, 1.2] * 2).action == "discard"
    with pytest.raises(ValueError):
        gate.judge([1, 2, 3, 4], [1, 2, 3, 4])  # not a planned look


def test_decide_alternates_order_and_uses_equal_runs():
    order = []
    gate = Gate((4,))
    verdict, c, i = gate.decide(lambda: order.append("c") or 0.0, lambda: order.append("i") or 0.0)
    assert "".join(order) == "icciicci"
    assert len(c) == len(i) == 4 and verdict.action == "discard"


def test_false_keeps_stay_near_alpha():
    rng, gate = np.random.default_rng(1), Gate()
    draw = lambda: rng.normal()
    kept = sum(gate.decide(draw, draw)[0].action == "keep" for _ in range(4000))
    assert kept / 4000 < 0.05 + 3 * math.sqrt(0.05 * 0.95 / 4000)


@pytest.mark.parametrize("bad", [dict(looks=()), dict(looks=(5, 5)), dict(looks=(1,)), dict(alpha=0),
                                 dict(give_up=0.01), dict(max_decisions=0)])
def test_bad_gates_are_refused(bad):
    with pytest.raises(ValueError):
        Gate(**bad)


def test_detectable_gain_matches_simulation():
    gain = detectable_gain(1.0, 10, 0.05)
    rng = np.random.default_rng(2)
    found = np.mean([welch_p(rng.normal(gain, 1, 10), rng.normal(0, 1, 10)) <= 0.05 for _ in range(4000)])
    assert found == pytest.approx(0.8, abs=0.03)


def test_noise_report():
    report = noise_report([1, 2, 3, 4, 5])
    assert report["largest_gap"] == 4
    assert report["sd_low"] < report["sd"] < report["sd_high"]
    with pytest.raises(ValueError):
        noise_report([1, 2])
