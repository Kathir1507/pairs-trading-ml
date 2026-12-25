"""Cointegration and copula pairs trading, with a machine learning filter on the trades.

Each window uses 252 days to choose pairs and the next 126 to trade them. Signals use the close
of day t and trade at the close of day t+1.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FORMATION, TRADING = 252, 126
TEST_START, TEST_END = "2021-01-01", "2025-12-31"
MAX_PAIRS, MAX_PER_STOCK = 100, 6
ADF_CRITICAL = -3.37          # 5% level for two cointegrated series with a constant
ENTRY_Z, CMPI_ENTRY = 2.0, 0.6
LAST_ENTRY = 10               # no new trades in the last 10 days of a window
COST = 0.0005                 # per dollar traded, each side
BORROW = 0.005 / 252          # per dollar short, per day


DATA = Path(__file__).resolve().parent / "data"


def load():
    prices = pd.read_csv(DATA / "prices.csv.gz", index_col="date", parse_dates=True).loc[:TEST_END]
    return prices, pd.read_csv(DATA / "universe.csv").set_index("symbol")["sector"].to_dict()


# ---------------------------------------------------------------- cointegration
def adf_t(resid):
    """ADF t-statistics with one lag and no constant, one per column of residuals."""
    d = np.diff(resid, axis=0)
    y, lag, dl = d[1:], resid[1:-1], d[:-1]
    a, b, c = (lag * lag).sum(0), (lag * dl).sum(0), (dl * dl).sum(0)
    p, q = (lag * y).sum(0), (dl * y).sum(0)
    det = a * c - b * b
    rho, g = (c * p - b * q) / det, (a * q - b * p) / det
    s2 = ((y - rho * lag - g * dl) ** 2).sum(0) / (len(y) - 2)
    return rho / np.sqrt(s2 * c / det), rho


def find_pairs(logp, sectors):
    """Same-sector pairs that pass the Engle-Granger test, strongest first."""
    rows = []
    for sector in sorted({sectors[n] for n in logp.columns}):
        names = [n for n in logp.columns if sectors[n] == sector]
        x = logp[names].to_numpy()
        xc = x - x.mean(0)
        var = (xc * xc).sum(0)
        for i, name in enumerate(names):  # regress stock i on every other stock in the sector
            beta = xc.T @ xc[:, i] / var
            t, rho = adf_t(np.delete(xc[:, [i]] - xc * beta, i, axis=1))
            for j, tj, rj in zip([k for k in range(len(names)) if k != i], t, rho):
                if tj < ADF_CRITICAL and 0.33 < beta[j] < 3 and -1 < rj < 0:
                    rows.append((name, names[j], sector, beta[j], tj, np.log(0.5) / np.log(1 + rj)))
    out, used, seen = [], {}, set()
    for r in sorted(rows, key=lambda r: r[4]):
        key = frozenset(r[:2])
        if key in seen or max(used.get(r[0], 0), used.get(r[1], 0)) >= MAX_PER_STOCK:
            continue
        seen.add(key)
        used[r[0]], used[r[1]] = used.get(r[0], 0) + 1, used.get(r[1], 0) + 1
        out.append(dict(zip(("y", "x", "sector", "beta", "adf_t", "half_life"), r)))
        if len(out) == MAX_PAIRS:
            break
    return out


# ---------------------------------------------------------------- copulas
EPS = 1e-4


def _debye(theta):
    x = np.linspace(1e-6, abs(theta), 400)
    d = np.trapezoid(x / np.expm1(x), x) / abs(theta)
    return d if theta > 0 else d + abs(theta) / 2


def _frank_theta(tau):
    lo, hi = 1e-3, 40
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if 1 - 4 / m * (1 - _debye(m)) < abs(tau) else (lo, m)
    return np.sign(tau) * m


def log_density(family, par, u, v):
    if family in ("gaussian", "t"):
        r = par[0]
        if family == "gaussian":
            a, b = stats.norm.ppf(u), stats.norm.ppf(v)
            return -0.5 * np.log(1 - r * r) - (r * r * (a * a + b * b) - 2 * r * a * b) / (2 * (1 - r * r))
        n = par[1]
        a, b = stats.t.ppf(u, n), stats.t.ppf(v, n)
        joint = stats.multivariate_t([0, 0], [[1, r], [r, 1]], df=n).logpdf(np.column_stack([a, b]))
        return joint - stats.t.logpdf(a, n) - stats.t.logpdf(b, n)
    k = par[0]
    if family == "clayton":
        return np.log1p(k) - (k + 1) * (np.log(u) + np.log(v)) - (2 + 1 / k) * np.log(u ** -k + v ** -k - 1)
    if family == "gumbel":
        x, y = -np.log(u), -np.log(v)
        s = x ** k + y ** k
        w = s ** (1 / k)
        return -w + (k - 1) * (np.log(x) + np.log(y)) + x + y + (1 / k - 2) * np.log(s) + np.log(w + k - 1)
    e = np.exp  # frank
    return np.log(k * (1 - e(-k)) * e(-k * (u + v))) - 2 * np.log(np.abs(1 - e(-k) - (1 - e(-k * u)) * (1 - e(-k * v))))


def conditional(family, par, u, v):
    """P(U <= u | V = v). Every family here is symmetric, so swap the arguments for the other one."""
    if family == "gaussian":
        return stats.norm.cdf((stats.norm.ppf(u) - par[0] * stats.norm.ppf(v)) / np.sqrt(1 - par[0] ** 2))
    if family == "t":
        r, n = par
        a, b = stats.t.ppf(u, n), stats.t.ppf(v, n)
        return stats.t.cdf((a - r * b) * np.sqrt((n + 1) / ((n + b * b) * (1 - r * r))), n + 1)
    k = par[0]
    if family == "clayton":
        return v ** (-k - 1) * (u ** -k + v ** -k - 1) ** (-1 / k - 1)
    if family == "gumbel":
        x, y = -np.log(u), -np.log(v)
        s = x ** k + y ** k
        return np.exp(-s ** (1 / k)) * s ** (1 / k - 1) * y ** (k - 1) / v
    a, b, c = np.expm1(-k * u), np.expm1(-k * v), np.expm1(-k)
    return a * (b + 1) / (c + a * b)


def fit_copula(u, v):
    """Fit five families from Kendall's tau and keep the one with the lowest AIC."""
    tau = float(np.clip(stats.kendalltau(u, v).statistic, -0.95, 0.95))
    r = np.sin(np.pi * tau / 2)
    options = [("gaussian", (r,))] + [("t", (r, n)) for n in (3, 5, 8, 15)]
    if tau > 0.02:
        options += [("clayton", (2 * tau / (1 - tau),)), ("gumbel", (1 / (1 - tau),))]
    if abs(tau) > 0.02:
        options.append(("frank", (_frank_theta(tau),)))
    aic = [2 * len(p) - 2 * np.sum(log_density(f, p, u, v)) for f, p in options]
    family, par = options[int(np.nanargmin(aic))]
    return family, par, tau


def to_uniform(sample, values):
    """Empirical distribution function of the formation sample, kept away from 0 and 1."""
    return np.clip(np.searchsorted(np.sort(sample), values, side="right") / (len(sample) + 1), 0.5 / len(sample), 1 - 0.5 / len(sample))


def lower_tail(family, par):
    if family == "clayton":
        return 2 ** (-1 / par[0])
    if family == "t":
        r, n = par
        return 2 * stats.t.cdf(-np.sqrt((n + 1) * (1 - r) / (1 + r)), n + 1)
    return 0.0


# ---------------------------------------------------------------- trading
def trade(py, px, side, w, entry, exit_):
    """Daily net profit of one trade per $1 of long plus short. side=1 is long y and short x."""
    gross = 1 + w
    qy, qx = side / gross / py[entry], -side * w / gross / px[entry]
    pnl = np.zeros(len(py))
    pnl[entry + 1 : exit_ + 1] = qy * np.diff(py[entry : exit_ + 1]) + qx * np.diff(px[entry : exit_ + 1])
    short = 1 / gross if side < 0 else w / gross
    pnl[entry + 1 : exit_ + 1] -= BORROW * short
    pnl[entry] -= COST
    pnl[exit_] -= COST * (abs(qy) * py[exit_] + abs(qx) * px[exit_])
    return pnl


def run_rule(signal, done):
    """(signal day, side, signal day of exit) for each trade. One position at a time."""
    out, day, n = [], 0, len(signal)
    while day < n - LAST_ENTRY:
        side = signal[day]
        if side == 0:
            day += 1
            continue
        end = next((k for k in range(day + 1, n - 1) if done(k, side)), n - 2)
        out.append((day, int(side), end))
        day = end + 1
    return out


def run_window(prices, sectors, start, market):
    """All candidate trades of one window, from both the cointegration and the copula rule."""
    form, live = prices.iloc[start - FORMATION : start], prices.iloc[start - 1 : start + TRADING]
    ok = form.columns[form.notna().all() & live.iloc[0].notna()]
    form, live = form[ok], live[ok].ffill()  # a delisted stock is held at its last price
    logf, logl = np.log(form), np.log(live)
    trades = []
    for rank, p in enumerate(find_pairs(logf, sectors)):
        y, x, beta = p["y"], p["x"], p["beta"]
        s = (logf[y] - beta * logf[x]).to_numpy()
        z = (((logl[y] - beta * logl[x]).to_numpy() - s.mean()) / s.std())[1:]
        ry, rx = np.diff(logf[y]), np.diff(logf[x])
        u, v = to_uniform(ry, ry), to_uniform(rx, rx)
        family, par, tau = fit_copula(u, v)
        lu, lv = to_uniform(ry, np.diff(logl[y])), to_uniform(rx, np.diff(logl[x]))
        h_y = np.clip(conditional(family, par, lu, lv), EPS, 1 - EPS)
        h_x = np.clip(conditional(family, par, lv, lu), EPS, 1 - EPS)
        m_y, m_x = np.cumsum(h_y - 0.5), np.cumsum(h_x - 0.5)  # cumulative mispricing
        py, px = live[y].to_numpy()[1:], live[x].to_numpy()[1:]
        ds, dz = np.diff(s), np.diff(z, prepend=(s[-1] - s.mean()) / s.std())
        for rule in ("cointegration", "copula"):
            if rule == "cointegration":
                found = run_rule(np.where(z > ENTRY_Z, -1, np.where(z < -ENTRY_Z, 1, 0)), lambda k, side: z[k] * side >= 0)
                w = beta
            else:
                sig = np.where((m_y > CMPI_ENTRY) & (m_x < -CMPI_ENTRY), -1, np.where((m_y < -CMPI_ENTRY) & (m_x > CMPI_ENTRY), 1, 0))
                found = run_rule(sig, lambda k, side: m_y[k] * side >= 0 or m_x[k] * side <= 0)
                w = 1.0
            for t, side, end in found:
                pnl = trade(py, px, side, w, t + 1, end + 1)
                day = start + t
                trades.append({
                    "rule": rule, "y": y, "x": x, "window": start, "signal": day, "exit": start + end + 1, "side": side,
                    "net": pnl.sum(), "pnl": pnl, "converged": end < len(z) - 2, "family": family, "rank": rank, "sector": p["sector"],
                    # Features: everything below is known at the close of the signal day.
                    "z": -side * z[t], "z_change_5d": -side * (z[t] - z[max(t - 5, 0)]), "adf_t": p["adf_t"], "half_life": p["half_life"],
                    "beta": beta, "tau": tau, "tail": lower_tail(family, par), "mispricing": side * (m_x[t] - m_y[t]) / 2,
                    "h_today": side * (h_x[t] - h_y[t]), "vol_ratio": (dz[max(t - 20, 0) : t + 1].std() if t > 4 else ds[-21:].std() / s.std()) * s.std() / ds.std(),
                    "days_in": t, "market_vol": market["vol"].iloc[day], "market_ret": market["ret"].iloc[day],
                    "corr_recent": np.corrcoef(np.r_[ry, np.diff(logl[y])[: t + 1]][-40:], np.r_[rx, np.diff(logl[x])[: t + 1]][-40:])[0, 1],
                })
    return trades


FEATURES = ["z", "z_change_5d", "adf_t", "half_life", "beta", "tau", "tail", "mispricing", "h_today", "vol_ratio", "days_in", "market_vol", "market_ret", "corr_recent"]


def all_trades(prices, sectors):
    r = prices.pct_change(fill_method=None).mean(axis=1)
    market = {"vol": r.rolling(21).std() * np.sqrt(252), "ret": r.rolling(21).sum()}
    rows, anchor = [], prices.index.searchsorted(pd.Timestamp(TEST_START))
    first = FORMATION + (anchor - FORMATION) % TRADING  # so that a window begins on the first test day
    for start in range(first, len(prices) - 2 * LAST_ENTRY, TRADING):  # the last window can be short
        rows += run_window(prices, sectors, start, market)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- machine learning filter
def boosted_trees():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=5, random_state=0)


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10))


def walk_forward(trades, make_model, min_trades=300):
    """Score each window's trades with a model trained only on trades that closed before it began.
    `keep` marks trades scoring above the median score of the training trades."""
    out = trades.assign(score=np.nan, keep=False)
    for w in sorted(trades["window"].unique()):
        past, now = trades[trades["exit"] < w], trades["window"] == w
        if len(past) < min_trades:
            continue
        m = make_model().fit(past[FEATURES], past["net"] > 0)
        s = m.predict_proba(trades.loc[now, FEATURES])[:, 1]
        out.loc[now, "score"] = s
        out.loc[now, "keep"] = s > np.median(m.predict_proba(past[FEATURES])[:, 1])
    return out


def portfolio(trades, dates):
    """Daily return on capital, with an equal share set aside for each of the window's 100 pairs."""
    r = np.zeros(len(dates))
    for w, pnl in zip(trades["window"], trades["pnl"]):
        r[w : w + len(pnl)] += pnl / MAX_PAIRS
    return pd.Series(r, index=dates)


def sharpe(r):
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0


def performance(r, trades):
    curve = r.cumsum()
    return {"trades": len(trades), "win rate": (trades["net"] > 0).mean(), "net per trade (bp)": trades["net"].mean() * 1e4,
            "return per year": r.mean() * 252, "volatility": r.std() * np.sqrt(252), "Sharpe": sharpe(r),
            "worst drawdown": (curve - curve.cummax().clip(lower=0)).min()}


def bootstrap_sharpe(r, block=21, draws=2000, seed=1):
    x, rng = r.to_numpy(), np.random.default_rng(seed)
    n = len(x)
    idx = (rng.integers(0, n - block + 1, (draws, -(-n // block)))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    s = x[idx]
    return np.percentile(s.mean(1) / s.std(1) * np.sqrt(252), [2.5, 97.5])


def random_filter(trades, dates, period, draws=1000, seed=1):
    """Sharpe ratios from keeping the same number of trades per window at random."""
    rng, first = np.random.default_rng(seed), dates.get_loc(period[0])
    n = len(period)
    daily = np.zeros((len(trades), n))
    for i, (w, pnl) in enumerate(zip(trades["window"], trades["pnl"])):
        a, b = max(w - first, 0), min(w - first + len(pnl), n)
        if b > a:
            daily[i, a:b] = pnl[a - (w - first) : b - (w - first)]
    groups = [(np.flatnonzero(trades["window"] == w), int(trades.loc[trades["window"] == w, "keep"].sum())) for w in trades["window"].unique()]
    out = []
    for _ in range(draws):
        pick = np.concatenate([rng.choice(g, k, replace=False) for g, k in groups])
        out.append(sharpe(daily[pick].sum(0)))
    return np.array(out)
