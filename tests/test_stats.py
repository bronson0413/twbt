import numpy as np
import pytest

from twbt.research.stats import (
    deflated_sharpe,
    expected_max_sharpe,
    newey_west_se,
    nw_t,
    ols_hac,
    probabilistic_sharpe,
)


def test_nw_with_zero_lags_is_plain_standard_error():
    x = np.random.default_rng(0).normal(0, 1, 500)
    assert newey_west_se(x, 0) == pytest.approx(x.std(ddof=0) / np.sqrt(len(x)))


def test_nw_widens_for_positively_autocorrelated_series():
    rng = np.random.default_rng(1)
    e = rng.normal(0, 1, 5000)
    ar = np.empty_like(e)
    ar[0] = e[0]
    for i in range(1, len(e)):
        ar[i] = 0.6 * ar[i - 1] + e[i]
    assert newey_west_se(ar, 10) > 1.5 * newey_west_se(ar, 0)


def test_ols_constant_only_matches_series_nw():
    x = np.random.default_rng(2).normal(0.1, 1, 300)
    res = ols_hac(x, np.empty((300, 0)), [], lags=4)
    assert res.params[0] == pytest.approx(x.mean())
    assert res.se[0] == pytest.approx(newey_west_se(x, 4))


def test_ols_recovers_alpha_and_beta():
    rng = np.random.default_rng(3)
    m = rng.normal(0.01, 0.05, 2000)
    y = 0.002 + 1.2 * m + rng.normal(0, 0.01, 2000)
    res = ols_hac(y, m, ["mkt"])
    assert res.params[0] == pytest.approx(0.002, abs=5e-4)
    assert res.params[1] == pytest.approx(1.2, abs=0.02)
    assert res.t[0] > 5 and res.r2 > 0.9


def test_psr_and_dsr_behave():
    rng = np.random.default_rng(4)
    good = rng.normal(0.02, 0.05, 240)          # monthly SR 0.4
    noise = rng.normal(0.0, 0.05, 240)
    assert probabilistic_sharpe(good) > 0.99
    assert 0.05 < probabilistic_sharpe(noise) < 0.95
    # more trials → higher hurdle → lower DSR
    d10 = deflated_sharpe(good, 10, 0.01)
    d100 = deflated_sharpe(good, 100, 0.01)
    assert d10["sr0"] < d100["sr0"] and d10["dsr"] > d100["dsr"]
    assert expected_max_sharpe(1, 0.01) == 0.0


def test_expected_max_sharpe_matches_simulation():
    rng = np.random.default_rng(5)
    n, t = 50, 120
    maxima = []
    for _ in range(300):
        r = rng.normal(0, 1, (n, t))                 # n skill-less strategies
        maxima.append((r.mean(1) / r.std(1, ddof=1)).max())
    var_sr = 1 / t
    assert np.mean(maxima) == pytest.approx(expected_max_sharpe(n, var_sr), rel=0.08)


def test_nw_t_ignores_nans():
    assert np.isfinite(nw_t([0.1, np.nan, 0.2, 0.15, 0.05]))
