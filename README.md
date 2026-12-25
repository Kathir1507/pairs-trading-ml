# Can machine learning rescue pairs trading?

Cointegration and copula pairs trading on large US stocks, with a machine learning filter, tested on January 2021 to December 2025.

**Short answer: no.** Both strategies lost money, and the filter was no better than skipping trades at random. **[Open the notebook](pairs_trading.ipynb)** for the full results.

![Total return after costs, 2021 to 2025. Both rules end below zero, with or without the model.](figures/returns.png)

| | Trades | Win rate | Return per year | Sharpe | Random filters that did as well |
|---|---|---|---|---|---|
| Cointegration, all trades | 1,085 | 55.6% | -1.7% | -0.62 | |
| Cointegration + boosted trees | 523 | 59.3% | -0.7% | -0.49 | 52% |
| Cointegration + logistic regression | 520 | 60.6% | -0.4% | -0.29 | 7% |
| Copula, all trades | 1,868 | 61.8% | -2.1% | -0.95 | |
| Copula + boosted trees | 951 | 64.5% | -1.3% | -0.85 | 39% |
| Copula + logistic regression | 932 | 65.9% | -1.0% | -0.69 | 20% |

## What went wrong

![Trades whose gap closed made money. Trades whose gap never closed lost about 6% each.](figures/convergence.png)

- **Pairs broke.** 59% of cointegration trades never closed their gap in time and lost 5.7% on average. The worst were shorts of Western Digital, Micron, Alphabet and Lam Research in 2025.
- **The model learned the wrong target.** It predicted whether a trade wins, and did raise the win rate slightly. Profit depends on the size of the losses.
- **Costs were not the cause.** Both rules lost money before costs too.

## Method

1. **Stocks:** the 200 most traded S&P 500 members over 2013 to early 2018, fixed before the test. 177 still have prices.
2. **Pairs:** every six months, same-sector pairs that pass the Engle-Granger test over the past year. At most 100 pairs.
3. **Cointegration rule:** trade a gap of more than 2 standard deviations until it returns to its average.
4. **Copula rule:** fit Gaussian, Student t, Clayton, Gumbel and Frank copulas, keep the best by AIC, and trade persistent mispricing.
5. **Filter:** score each trade from 14 facts known that day and skip the weaker ones.

## How it avoids fooling itself

- Rules and settings were fixed on 2013 to early 2018 prices and not changed after seeing 2021 to 2025.
- The model is retrained for each window, only on trades that had already closed.
- A test changes all prices after a given day and checks that no earlier signal moves.
- Another test plants a real edge in made-up prices and checks that the code finds it, so a loss is not just a broken program.
- Trades happen one day after the signal and pay trading and borrowing costs.

## Limits

23 stocks are missing, mostly after takeovers, with an unknown effect. Closing prices ignore price impact and shares that cannot be borrowed. This is one design in one market over five years, so it does not show that every version fails.

## Run it

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook pairs_trading.ipynb
```

```bash
python -m unittest
```

| File | Purpose |
|---|---|
| `pairs_trading.ipynb` | The analysis, with charts and results |
| `pairs.py` | Pair selection, copulas, trading rules, filter and metrics |
| `test_pairs.py` | Tests, including look-ahead and planted-edge checks |
| `data/` | Stock list and adjusted closing prices |
| `scripts/fetch_prices.py` | Downloads the prices, through the **Fetch prices** workflow |

Prices come from Yahoo Finance through yfinance, which is unofficial and meant for personal and research use. Built with Claude Code as an AI coding assistant. Not investment advice.
