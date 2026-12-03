"""Statistics used by the deep study, implemented directly (no statsmodels).

* Newey-West (1987) HAC standard errors: monthly return series are
  autocorrelated, and plain t-stats overstate significance.
* OLS with HAC covariance, for factor regressions and Fama-MacBeth.
* Probabilistic and Deflated Sharpe Ratio (Bailey & López de Prado 2012, 2014):
  how likely the true Sharpe is above zero, given skew, fat tails and how many
  strategies were tried before this one was picked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def nw_lags(n: int) -> int:
    """Newey-West rule of thumb: floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9))) if n > 0 else 0


def newey_west_se(x, lags: int | None = None) -> float:
    """HAC standard error of the mean of ``x`` (Bartlett kernel)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.nan
    lags = nw_lags(n) if lags is None else lags
    e = x - x.mean()
    s = e @ e / n
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1 - lag / (lags + 1)
        s += 2 * w * (e[lag:] @ e[:-lag]) / n
    return float(np.sqrt(max(s, 0) / n))


def nw_t(x, lags: int | None = None) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    se = newey_west_se(x, lags)
    return float(x.mean() / se) if se and np.isfinite(se) and se > 0 else np.nan


@dataclass
class OLSResult:
    params: np.ndarray
    se: np.ndarray
    t: np.ndarray
    r2: float
    n: int
    names: list[str]

    def as_dict(self) -> dict:
        return {k: {"coef": float(b), "se": float(s), "t": float(t)}
                for k, b, s, t in zip(self.names, self.params, self.se, self.t, strict=True)} | {
            "r2": self.r2, "n": self.n}


def ols_hac(y, X, names: list[str], lags: int | None = None, add_const: bool = True) -> OLSResult:
    """OLS of y on X with Newey-West covariance. Rows with any NaN are dropped."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if add_const:
        X = np.column_stack([np.ones(len(X)), X])
        names = ["const", *names]
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    if n <= k:
        nan = np.full(k, np.nan)
        return OLSResult(nan, nan, nan, np.nan, n, names)
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    lags = nw_lags(n) if lags is None else lags
    xu = X * u[:, None]
    s = xu.T @ xu
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1 - lag / (lags + 1)
        g = xu[lag:].T @ xu[:-lag]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    tss = ((y - y.mean()) ** 2).sum()
    r2 = float(1 - (u @ u) / tss) if tss > 0 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    return OLSResult(beta, se, t, r2, n, names)


# -- Sharpe ratio inference -------------------------------------------------------


def _moments(r: np.ndarray) -> tuple[float, float, float]:
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1)
    z = (r - r.mean()) / r.std(ddof=0)
    return float(r.mean() / sd), float((z**3).mean()), float((z**4).mean())


def probabilistic_sharpe(r, sr_benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > ``sr_benchmark``) given T, skew and kurtosis."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 3:
        return np.nan
    sr, skew, kurt = _moments(r)
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(norm.cdf((sr - sr_benchmark) * np.sqrt(t - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` skill-less strategies."""
    if n_trials < 2 or var_sr <= 0:
        return 0.0
    return float(np.sqrt(var_sr) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
        + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(r, n_trials: int, var_sr: float) -> dict[str, float]:
    """Deflated Sharpe Ratio: PSR against the best Sharpe luck alone would produce.

    ``var_sr``: variance of the per-period Sharpe ratios across the trials.
    """
    sr0 = expected_max_sharpe(n_trials, var_sr)
    r = np.asarray(r, dtype=float)
    sr, skew, kurt = _moments(r[np.isfinite(r)])
    return {"sr": sr, "sr0": sr0, "n_trials": n_trials, "var_sr": var_sr,
            "skew": skew, "kurtosis": kurt, "dsr": probabilistic_sharpe(r, sr0),
            "psr": probabilistic_sharpe(r, 0.0)}
