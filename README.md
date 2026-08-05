# Bunker Fuel Market-Risk Engine, VaR and Expected Shortfall

A market-risk toolkit that estimates **Value at Risk (VaR)** and **Expected Shortfall (ES)**
for marine bunker fuel prices, built on **7 years of public daily price data**.

Unlike a textbook VaR demo, this project runs on real market data and is deliberately honest
about model quality. It *backtests* every model and reports which ones actually hold up,
rather than presenting a single headline number.

---

## The headline finding

Producing a VaR number is easy. Proving it works is the hard part. Backtesting three models
walk-forward over roughly 1,500 out-of-sample days gives a clear, layered result:

| Model | Breaches | Kupiec p (count) | Christoffersen p (timing) | Verdict |
|---|---|---|---|---|
| Historical (static) | 19 | 0.322 &#10003; | **0.001 &#10007;** | fails independence |
| EWMA-Normal (vol-reactive) | 27 | 0.005 &#10007; | 0.011 &#10007; | fails both |
| **EWMA-t (vol-reactive plus fat tail)** | 11 | 0.274 &#10003; | **0.067 &#10003;** | **passes both** |

*(p-values: above 0.05 = pass, below = fail.)*

The static historical model gets the breach *count* right but the breaches **cluster in time**.
A flat 250-day window reacts slowly when volatility spikes (COVID 2020, the 2022 oil surge),
so violations bunch up. Making volatility reactive (**EWMA**, RiskMetrics lambda=0.94) helps the
clustering, but a thin Gaussian tail then lets too many breaches through. Only combining both,
volatility-reactivity **and** a Student-t fat tail (**EWMA-t**), passes both tests.

Each model fixes one flaw and exposes the next, until the model that respects both properties
of the data (changing volatility *and* fat tails) is the one that survives.

---

## What VaR and ES mean

**VaR** answers *"how much could I lose on a bad day?"* A 99% 1-day VaR of 3.76% means: on 99
days out of 100 the loss should stay under 3.76%, and only the worst 1 day in 100 should exceed it.

**ES** (Expected Shortfall) answers the sharper follow-up: *"on that rare day you do break
through, how bad is it on average?"* If VaR marks the cliff edge, ES measures the drop.

---

## Methods

Five estimators, because there is no single "correct" way to compute VaR and comparing them
is itself informative:

| Method | Idea | Strength | Weakness |
|---|---|---|---|
| Historical | Empirical loss quantile | No distribution assumed, uses reality directly | Only knows crashes already in the data |
| Parametric (Normal) | Gaussian, closed-form ES | Fast, smooth | Thin tails understate extreme risk |
| Parametric (Student-t) | Fat-tailed distribution, closed-form ES | Captures extreme days | One extra parameter to fit |
| Monte Carlo | Simulated horizon returns, antithetic variance reduction | Flexible, extensible | Compute cost |
| **EWMA / EWMA-t** | Volatility-reactive (RiskMetrics lambda=0.94), optional Student-t tail | Tracks changing volatility regimes | Fixed decay, not fully fitted |

**Two coverage backtests**

- **Kupiec POF**: is the *number* of VaR breaches right? (unconditional coverage)
- **Christoffersen**: are breaches *independent*, or do they cluster in volatile regimes?

A model can pass Kupiec but fail Christoffersen, right count, wrong timing. Both matter.

**Interactive Plotly dashboard**: rolling VaR vs realised returns with breaches flagged,
loss distribution with VaR/ES markers, and a method comparison.

---

## Data

Public **Ship & Bunker** global-average daily bunker prices, obtained via the free
**USDA Agricultural Transport Open Data** mirror. Roughly 7 years of daily VLSFO / MGO / IFO prices
across about 20 major bunkering ports. Because it is a single global-average benchmark sampled
daily, each return reflects genuine market movement (no port-mix or irregular-sampling noise).

The dataset is a snapshot in time. To refresh, download a newer copy of the CSV from the USDA
source and re-run. The newer file simply appends more recent days, extending the history.

---

## How it's built

The project is a small pipeline of two separate parts. Cleaning is kept separate from
analysis, so if the raw file format ever changes, only the cleaner needs updating:

```
Daily_Bunker_Fuel_Prices_*.csv  --->  load_shipandbunker.py  --->  sb_prices.csv
   (raw public download)              (cleaner)                    (tidy daily prices)
                                                                        |
                                                        var_es_engine.py  --->  var_dashboard.html
                                                        (VaR/ES + backtests + dashboard)
```

## Quick start

```bash
pip install numpy pandas scipy plotly

# 1. Clean the raw USDA CSV into a tidy daily price series
python load_shipandbunker.py Daily_Bunker_Fuel_Prices_YYYYMMDD.csv   # -> sb_prices.csv

# 2. Run the risk engine + build the dashboard
python var_es_engine.py
# -> prints VaR/ES tables + backtest results, writes var_dashboard.html
```

Change the fuel grade (VLSFO / MGO / IFO380) via the `GRADE` constant in `main()`.

---

## Results on the real data

On roughly 1,750 daily observations (Oct 2019 to Jun 2026), the VLSFO 99% 1-day VaR lands around
**3.3 to 3.8%** across methods, realistic for bunker fuel, with the fat-tail methods (Historical,
Student-t) sitting slightly above the Gaussian estimate, as expected. The window spans the
COVID-2020 crash and the 2022 oil spike, which is why the volatility-clustering and fat-tail
effects show up so clearly in the backtest.

> The engine also handles short series gracefully. On any input under about 300 observations it
> shrinks the backtest window and prints an `ILLUSTRATIVE ONLY` warning, with a matching
> caption on the dashboard.

---

## Concepts worth knowing (the financial intuition)

- **VaR is not coherent, ES is.** ES (the mean loss beyond VaR) satisfies subadditivity, which
  is why Basel moved toward it as the preferred tail-risk measure.
- **Fat tails.** Real returns aren't Gaussian. Extreme days happen more often than a bell
  curve predicts. The Student-t and historical methods both allow a heavier tail.
- **sqrt-time scaling.** 1-day risk is scaled to an *h*-day horizon by sqrt(h), valid under
  i.i.d. returns, an approximation the code notes.
- **No look-ahead.** The backtest is strictly walk-forward. Each day's VaR uses only prior data.

---

## Files

| File | Purpose |
|---|---|
| `var_es_engine.py` | VaR/ES estimators, backtests, dashboard builder |
| `load_shipandbunker.py` | USDA / Ship & Bunker CSV to clean daily price series (`sb_prices.csv`) |
| `sb_prices.csv` | Cleaned daily prices (~7yr), the VaR engine's input |
| `var_dashboard.html` | Generated interactive dashboard |

---

## Possible extensions

- Full **GARCH(1,1)** volatility (MLE-fitted) as a step beyond EWMA's fixed decay
- Portfolio VaR across a multi-port fuel book (covariance / copula)
- Streamlit front-end for interactive confidence / horizon selection
- Component VaR to attribute risk by port or grade

---

*Built in Python (NumPy, SciPy, pandas, Plotly). Data: public Ship & Bunker daily bunker
prices via the USDA open-data mirror.*

