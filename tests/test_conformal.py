import itertools

import numpy as np

from triage.conformal import GRID, calibrate, cp_upper


def test_cp_upper_matches_closed_forms():
    assert abs(cp_upper(0, 100, 0.1) - (1 - 0.1 ** (1 / 100))) < 1e-9  # zero errors: 1 - delta^(1/n)
    assert cp_upper(100, 100, 0.1) == 1.0 and cp_upper(0, 0, 0.1) == 1.0
    ups = [cp_upper(k, 200, 0.1) for k in range(30)]
    assert all(b > a for a, b in itertools.pairwise(ups)) and all(u > k / 200 for k, u in enumerate(ups))


def test_the_promise_holds_when_the_true_error_rate_is_known():
    # A model whose confidence is exactly its accuracy: handled at threshold t, the true error rate is 1 - E[c | c >= t].
    rng = np.random.default_rng(1)
    alpha, delta, trials, broken, made = 0.10, 0.1, 300, 0, 0

    def true_risk(t):  # confidence ~ Beta(6, 1): density 6 c^5, so E[1-c | c>=t] has a closed form
        return 1 - (6 / 7) * (1 - t**7) / (1 - t**6)

    for _ in range(trials):
        conf = rng.beta(6, 1, 3000)
        correct = rng.random(3000) < conf
        c = calibrate(conf, correct, alpha, delta)
        if c is not None:
            made += 1
            broken += true_risk(c["threshold"]) > alpha
    assert made > trials // 2  # a threshold is usually found, so the test is not vacuous
    slack = 2 * (delta * (1 - delta) / trials) ** 0.5  # the count of broken promises is itself a noisy estimate
    assert broken / trials <= delta + slack  # the promise may fail at most delta of the time


def test_no_threshold_when_the_model_is_bad_and_threshold_is_in_the_fixed_grid():
    rng = np.random.default_rng(2)
    assert calibrate(rng.random(500), rng.random(500) < 0.5, 0.05, 0.1) is None
    conf = np.full(2000, 0.97)
    c = calibrate(conf, np.ones(2000, bool), 0.05, 0.1)
    assert c is not None and c["threshold"] in GRID and c["errors"] == 0


def test_certified_thresholds_round_up_never_down(tmp_path):
    import json

    from triage.conformal import certified

    f = tmp_path / "c.json"
    f.write_text(
        json.dumps({"delta": 0.1, "final": {"baseline": {"0.02": {"threshold": 0.785}, "0.05": {"threshold": 0.485}, "0.01": None}}})
    )
    got = certified("baseline", f)
    assert [(g["alpha"], round(g["threshold"], 2)) for g in got] == [(0.02, 0.8), (0.05, 0.5)]
    assert certified("ensemble", f) == [] and certified("baseline", tmp_path / "missing.json") == []
