# Hedging feedback and the gap between implied and realised volatility

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/d9nk/fin-math_project/blob/main/finmath_project_nb.ipynb)

Final project of the course Financial Mathematics, HSE University, Faculty of Computer Science, December 2026.

Egor Kuznetsow, Daniil Kurbatov, Dmitriy Gusev

Options on the S&P 500 are on average sold at a higher volatility than the one that follows. We ask how much of this gap the option dealers create themselves. A dealer who sold an option has to buy the stock after a rise and sell it after a fall to stay hedged. If these orders move the price, the hedge becomes more expensive, and dealers who learn their costs charge for it.

We simulate a market of 300 agents calibrated to the S&P 500 and run every market twice, once with the orders of the hedge moving the price and once without. The two runs share every random number, so the difference between them is the effect of hedging.

| Hypothesis | Effect on the gap, points of variance | 95% interval | Test |
|---|---|---|---|
| H1: hedging that moves the price raises the gap | +4.55 | [4.34, 4.76] | paired t-test, 300 worlds |
| H2: the sign turns around when the dealers are the buyers | -4.43 | [-4.62, -4.23] | Wilcoxon signed-rank, 300 worlds |
| H3: the change is larger with one expiry date than with a new issue every day | 2.87 | [2.70, 3.04] | interaction in a regression, 299 worlds |

One point is one per cent of the realised variance. All three null hypotheses are rejected at the 5% level with Holm's correction. At the strength of the feedback that we assume, the effect in H1 is about a fifth of the gap in the data. This is the case in which all options share one strike and one expiry date; when they are spread over many, as in the real market, it is 7%.

## Where to start

The button above opens the notebook `finmath_project_nb.ipynb` in Google Colab. Choose Runtime, Run all. It goes through the whole project in two to three minutes: the idea, the market, one world run twice, a small experiment that runs live, the three tests and the GARCH dealers.

## Running the code

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
make all
```

`make all` downloads the data and recomputes every number, table and figure of the report. It takes about 16 minutes on 16 cores: 10 for the calibration, 5 for the 6 900 runs of the experiment. The results were produced with Python 3.14.7 and the package versions in `requirements.txt`.

| Step | Command | Writes |
|---|---|---|
| download the data | `make data` | `data/sp500.csv`, `data/vix.csv` |
| facts of the data | `make summary` | `results/data_summary.json` |
| option market on paths with a known answer | `make validate` | `results/validation.csv` |
| calibration | `make calibrate` | `results/calibration.json` |
| sizes predicted before the experiment | `make predict` | `results/prediction.csv` |
| experiment, 23 configurations in 300 worlds | `make experiments` | `results/replications.csv`, `results/paths/` |
| exploratory analysis | `make exploratory` | `results/exploratory.json` |
| tests of the hypotheses | `make statistics` | `results/tests.json` |
| dealers with a GARCH(1,1) forecast | `make garch` | `results/garch.json` |
| figures | `make figures` | `report/figures/` |
| numbers and tables of the report | `make numbers` | `report/generated/` |

The exploratory analysis and the run with GARCH dealers were added after the results of the three tests were known.

## What is where

| Path | Contents |
|---|---|
| `config.py` | parameters of the baseline market |
| `model/` | the market: speculators, clearing of the stock, option book, dealers and end-users, GARCH forecast, one run |
| `analysis/` | calibration, experiment, tests, figures, numbers of the report |
| `data/` | S&P 500 from Yahoo Finance (`^GSPC`) and VIX from CBOE, 3 January 2000 to 31 December 2025 |
| `results/` | everything the code computes |
| `tests/` | unit tests |

## Which function makes which figure

| In the report | Function |
|---|---|
| Figure 1, idea of the hypotheses | `hedging_and_gamma` in `analysis/figures.py` |
| Figure 2, agents and markets | `market_diagram` |
| Figure 3, VIX and realised volatility | `vix_against_realised` |
| Figure 4, stylized facts | `stylized_facts` |
| Figure 5, footprint in the three markets | `footprint_histograms` |
| Table 1, agents | `agents_table` in `analysis/report_numbers.py` |
| Table 2, parameters | `parameters_table` |
| Table 3, statistics of returns | `moments_table` |
| Table 4, sensitivity | `sensitivity_table` |
| Table 5, tests | `tests_table` |
| numbers in the text | the functions `..._numbers` in `analysis/report_numbers.py` |

The slides show the same results in another style. The daily returns on slide 7 are the returns of `data/sp500.csv` and of `results/paths/base.csv`. `make figures` also draws a few figures that are in neither.

## Sources used in the code

- Black-Scholes prices and Greeks, the profit of a hedged position, historical and implied volatility, the Leland number and the fixed point of the stock price follow the lectures and seminars of the course.
- `model/heston.py` is adapted from the course notebook of Seminar 8.
- `model/speculators.py` and the estimation by simulated moments follow Franke and Westerhoff (2012), Structural stochastic volatility in asset pricing dynamics: Estimation and model contest, Journal of Economic Dynamics and Control 36(8).
- `model/garch.py` and `analysis/garch.py` follow Bollerslev (1986), Generalized autoregressive conditional heteroskedasticity, Journal of Econometrics 31(3). This is the model beyond the course.
