import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import pairs as P


def market(linked, days=900, seed=3):
    """20 made-up stocks. When linked, they form 10 pairs whose spreads revert to a mean."""
    g = np.random.default_rng(seed)
    logs = []
    for _ in range(10):
        common = np.cumsum(g.normal(0, 0.012, days))
        for _ in range(2):
            own = g.normal(0, 0.01, days)
            for t in range(1, days):
                own[t] += (0.9 if linked else 1.0) * own[t - 1]
            logs.append(4 + common + own)
    names = [f"S{i}" for i in range(20)]
    prices = pd.DataFrame(np.exp(np.array(logs).T), index=pd.bdate_range("2018-06-01", periods=days), columns=names)
    return prices, {n: "One" for n in names}


class Engine(unittest.TestCase):
    def test_no_look_ahead(self):
        """Changing prices after a day must not change any trade signalled up to that day."""
        prices, sectors = market(True)
        cut, known = 500, ["rule", "y", "x", "signal", "side"] + P.FEATURES
        changed = prices.copy()
        noise = np.random.default_rng(9).normal(0, 0.05, changed.iloc[cut + 1 :].shape)
        changed.iloc[cut + 1 :] *= np.exp(np.cumsum(noise, axis=0))
        a, b = [t.loc[t["signal"] <= cut, known].reset_index(drop=True) for t in (P.all_trades(prices, sectors), P.all_trades(changed, sectors))]
        self.assertGreater(len(a), 20)
        pd.testing.assert_frame_equal(a, b)

    def test_finds_a_planted_edge_and_nothing_in_noise(self):
        good, bad = (P.all_trades(*market(k)).query("rule == 'cointegration'")["net"] for k in (True, False))
        self.assertGreater(good.mean(), 0.01)
        self.assertLess(bad.mean(), good.mean() / 2)

    def test_trade_accounting(self):
        py, px = np.array([100.0, 100, 110, 110]), np.array([50.0, 50, 50, 50])
        pnl = P.trade(py, px, 1, 1.0, 1, 2)
        self.assertAlmostEqual(pnl.sum(), 0.05 - P.COST - P.COST * 1.05 - P.BORROW / 2)
        self.assertEqual(pnl[0], 0)

    def test_execution_waits_a_day(self):
        t = P.all_trades(*market(True)).iloc[0]
        first = np.flatnonzero(t["pnl"])[0]
        self.assertEqual(first, t["signal"] - t["window"] + 1)


class Copulas(unittest.TestCase):
    CASES = [("gaussian", (0.6,)), ("t", (0.6, 4)), ("clayton", (2.0,)), ("gumbel", (2.0,)), ("frank", (5.0,)), ("frank", (-5.0,))]

    def test_density_matches_conditional(self):
        """The conditional probability must be the integral of the density."""
        v, top = 0.3, 0.55
        u = np.linspace(1e-6, top, 20001)
        for family, par in self.CASES:
            area = np.trapezoid(np.exp(P.log_density(family, par, u, np.full_like(u, v))), u)
            self.assertAlmostEqual(area, float(P.conditional(family, par, np.array(top), np.array(v))), 3, family)

    def test_recovers_the_family(self):
        g = np.random.default_rng(0)
        e, w = g.gamma(0.5, size=4000), g.exponential(size=(4000, 2))
        u = (1 + w / e[:, None]) ** -0.5  # Clayton with theta = 2, whose tau is 0.5
        family, par, tau = P.fit_copula(u[:, 0], u[:, 1])
        self.assertEqual(family, "clayton")
        self.assertAlmostEqual(tau, 0.5, 1)


class Learning(unittest.TestCase):
    def test_trains_only_on_closed_trades(self):
        t = P.all_trades(*market(True))
        seen = []

        class Spy(LogisticRegression):
            def fit(self, X, y):
                seen.append(X.index)
                return super().fit(np.nan_to_num(X), y)

            def predict_proba(self, X):
                return super().predict_proba(np.nan_to_num(X))

        out = P.walk_forward(t, lambda: Spy(max_iter=2000), min_trades=20)
        scored = sorted(out.loc[out["score"].notna(), "window"].unique())
        self.assertEqual(len(seen), len(scored))
        for index, w in zip(seen, scored):
            self.assertLess(t.loc[index, "exit"].max(), w)


if __name__ == "__main__":
    unittest.main()
