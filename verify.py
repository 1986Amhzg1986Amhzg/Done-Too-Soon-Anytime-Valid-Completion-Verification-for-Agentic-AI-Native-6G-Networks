"""Core decision rules for intent-completion verification.

An intent is: "the fraction of samples whose KPI meets threshold tau is at least p0"
over a horizon. Each rule watches the 0/1 compliance stream x_1, x_2, ... and either
declares the intent fulfilled at some time t or never declares within T_max.
"""
import numpy as np


def fixed_window(x, w, p0):
    """Look once after w samples; declare if empirical fraction >= p0."""
    if len(x) < w:
        return None
    return w if x[:w].mean() >= p0 else None


def peeking(x, p0, t_min=1, T_max=None):
    """Greedy agent: re-check after every sample, declare at first pass."""
    T = len(x) if T_max is None else min(T_max, len(x))
    c = np.cumsum(x[:T]) / np.arange(1, T + 1)
    idx = np.nonzero(c[t_min - 1:] >= p0)[0]
    return int(idx[0] + t_min) if idx.size else None


def wilson_lcb(k, n, z):
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - rad) / den


def peeking_ci(x, p0, alpha=0.05, t_min=1, T_max=None):
    """Agent that peeks every sample but uses a fixed-n Wilson lower bound."""
    from scipy.stats import norm
    z = norm.ppf(1 - alpha)
    T = len(x) if T_max is None else min(T_max, len(x))
    k = np.cumsum(x[:T])
    n = np.arange(1, T + 1)
    lcb = wilson_lcb(k, n, z)
    idx = np.nonzero(lcb[t_min - 1:] >= p0)[0]
    return int(idx[0] + t_min) if idx.size else None


def betting_verifier(x, p0, alpha=0.05, b=1, T_max=None, c=0.5, prior_mean=0.5):
    """Proposed: anytime-valid test of H0: mean <= p0 by testing-by-betting on
    block means (block length b absorbs short-range dependence).

    Capital K_j = prod (1 + lam_j (Y_j - p0)), lam_j predictable in [0, c/p0].
    Under H0 (independent blocks with mean <= p0) K is a nonnegative
    supermartingale, so P(sup K >= 1/alpha) <= alpha (Ville's inequality).
    Returns the sample index at which the intent is declared, or None.
    """
    T = len(x) if T_max is None else min(T_max, len(x))
    nb = T // b
    if nb == 0:
        return None
    Y = x[: nb * b].reshape(nb, b).mean(axis=1)
    logK = 0.0
    thr = np.log(1.0 / alpha)
    s1, s2, n = prior_mean, prior_mean ** 2, 1  # one prior pseudo-observation for the plug-in bet
    lam_max = c / max(p0, 1e-9)
    for j, y in enumerate(Y):
        mu = s1 / n
        var = max(s2 / n - mu * mu, 1e-4)
        lam = (mu - p0) / (var + (mu - p0) ** 2)  # aGRAPA-style plug-in
        lam = min(max(lam, 0.0), lam_max)
        logK += np.log1p(lam * (y - p0))
        if logK >= thr:
            return (j + 1) * b
        s1 += y
        s2 += y * y
        n += 1
    return None


def integrated_act(x, max_lag=None):
    """Integrated autocorrelation time of a 0/1 (or real) series, with
    Sokal's automatic window. Returns tau_int >= 1."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    if n < 4 or x.var() == 0:
        return 1.0
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    max_lag = max_lag or n // 3
    tau = 1.0
    for m in range(1, max_lag):
        tau = 1 + 2 * acf[1:m + 1].sum()
        if m >= 5 * tau:
            break
    return max(tau, 1.0)


def sprt(x, p0, alpha=0.05, beta=0.20, delta=0.05, T_max=None):
    """Wald's SPRT on raw samples, H0: p = p0 vs H1: p = p0 + delta.
    Declares 'fulfilled' when the log-likelihood ratio crosses ln((1-beta)/alpha);
    stops without declaring when it falls below ln(beta/(1-alpha))."""
    p1 = min(p0 + delta, 0.999)
    up, lo = np.log((1 - beta) / alpha), np.log(beta / (1 - alpha))
    a, b = np.log(p1 / p0), np.log((1 - p1) / (1 - p0))
    T = len(x) if T_max is None else min(T_max, len(x))
    s = np.cumsum(np.where(x[:T] > 0.5, a, b))
    hit_up = np.nonzero(s >= up)[0]
    hit_lo = np.nonzero(s <= lo)[0]
    t_up = hit_up[0] if hit_up.size else None
    t_lo = hit_lo[0] if hit_lo.size else None
    if t_up is not None and (t_lo is None or t_up < t_lo):
        return int(t_up + 1)
    return None


def cusum(x, p0, alpha=0.05, delta=0.05, T_max=None):
    """Page's CUSUM for a shift of compliance from p0 to p0 + delta;
    declares at the first alarm, threshold h = ln(1/alpha)."""
    p1 = min(p0 + delta, 0.999)
    a, b = np.log(p1 / p0), np.log((1 - p1) / (1 - p0))
    h = np.log(1 / alpha)
    T = len(x) if T_max is None else min(T_max, len(x))
    w = 0.0
    for t in range(T):
        w = max(0.0, w + (a if x[t] > 0.5 else b))
        if w >= h:
            return t + 1
    return None
