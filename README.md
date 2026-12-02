# ACTSC 970 Project: Betting Against Beta

Replication of Frazzini and Pedersen (2014) on US stocks and the tests from
Novy-Marx and Velikov (2022), plus an out-of-sample check for 2013-2025.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

CRSP (CIZ / v2 format), the Fama-French and Pastor-Stambaugh factors, the daily
TED spread and CRSP's monthly Treasury indexes come from WRDS. The first run asks for your WRDS password and a Duo push:

```bash
python pull_wrds_data.py --user YOUR_WRDS_USERNAME --start 1925 --end 2025
```

The AQR BAB factor (`data/aqr_bab_monthly.xlsx`) is the "Betting Against Beta:
Equity Factors, Monthly" file from the AQR data library.

Hasbrouck's Gibbs effective cost estimates (`data/crspGibbs2009v01.txt`, used only as a
robustness check on trading costs) are the text file on his
[updated Gibbs estimates page](https://pages.stern.nyu.edu/~jhasbrou/Research/GibbsCurrent/gibbsCurrentIndex.html).
They run up to 2009.

The same script also downloads SOFR, the 3-month and 4-week T-bill rates and the Fed's
rate on bank reserves from [FRED](https://fred.stlouisfed.org) (no login needed). Step 8
uses them as a stand-in for the TED spread after 2018.

The Treasury yield curve (`data/feds200628.csv`, used for the Treasury BAB in step 7) is
the Gurkaynak, Sack and Wright zero-coupon curve, the CSV link on the Fed's
[yield curve page](https://www.federalreserve.gov/data/nominal-yield-curve.htm).

None of the data is included in this repo (CRSP is licensed through WRDS). All scripts
read from and write to a local `data/` folder.

## Papers

- Frazzini, A. and Pedersen, L. H. (2014). Betting against beta. *Journal of Financial Economics* 111(1), 1-25.
- Novy-Marx, R. and Velikov, M. (2022). Betting against betting against beta. *Journal of Financial Economics* 143(1), 80-106.

## Running

Run the steps in order. Each one reads the output of the previous steps from `data/`.

| Script | What it does | Output |
|---|---|---|
| `step1_betas.py` | FP betas (1y vol, 5y 3-day correlation, shrinkage) and the other estimators NV use (OLS on daily and 3-day returns, 5-year 3-day OLS, Dimson) at every month end | `data/betas.parquet` |
| `step2_spreads.py` | Abdi-Ranaldo (2017) monthly spread estimates from daily high/low/close, plus Hasbrouck's Gibbs costs | `data/spreads.parquet`, `data/gibbs_costs.parquet` |
| `step3_portfolios.py` | BAB factor and variants, beta deciles (equal and value weighted), small-stock exposure, turnover and trading costs, daily returns of BAB's two legs | `data/bab_series.parquet`, `data/deciles.parquet`, `data/bab_holdings.parquet`, `data/bab_weights.parquet`, `data/bab_legs_daily.parquet` |
| `step4_replication.py` | FP tables for 1931 to March 2012 and comparison with AQR's BAB | tables 1-3, figures 1-2 |
| `step5_novy_marx_velikov.py` | NV tests on their sample (1968-2019), including the directly hedged BAB and the vol elasticity behind the FP-beta bias | `nv_test*` tables, figures 3, 4, 6, 8, `data/directly_hedged_bab.parquet` |
| `step6_post_publication.py` | Before vs after FP's sample (April 2012 to 2025), plus long-only equal and value weighted market returns | `post_*` tables, figure 5, `data/market_returns.parquet` |
| `step7_treasury_bab.py` | BAB in US Treasuries (FP Table 6) and NV style checks on it, before and after 2012, plus a check on CRSP's Treasury indexes and regressions on the change in the 2s10s slope and on BAB's carry and rolldown | `bonds_*` tables, figure 7, `data/treasury_*.parquet` |
| `step8_ted_spread.py` | TED spread tests: FP Tables 9 and 10, NV Table 4 (and Table F1 for stocks), on stocks and Treasury BAB, before and after 2012, and again with a SOFR spread for 2018-2025 | `ted_*`, `ted_bonds_*`, `sofr_*` tables |

See `REPLICATION_NOTES.md` for what was implemented from each paper, what was left out, and our numbers next to the published ones.

`helpers.py` has the sample dates, factor models and the regression / table functions.
Tables are saved as `.csv` and `.tex` in `output/tables/`, figures as `.pdf` and `.png` in `output/figures/`.

Step 1 is the slow one (loads all of the daily file, roughly 1-2 GB of memory).

## Choices worth knowing about

- Market return for betas is the FF market (`mktrf + rf`), which is the CRSP value-weighted index.
- Betas use daily log excess returns. The OLS betas used for BAB are shrunk with the same weight (0.6) as the FP beta, so the versions of BAB only differ in the estimator.
- There are two OLS-beta versions of BAB: ours (1-year daily OLS, a harsher test) and NV's (5-year OLS on 3-day returns, their Appendix D).
- Portfolios are formed at the end of month t and held over t+1. Monthly CRSP returns already include delisting returns.
- Beta deciles use NYSE breakpoints. FP's Table 3 equal weights them; we also report value weighted deciles.
- NV's equal and value weighted BAB use the bottom and top thirds of stocks by beta. Their "implementable" BAB weights by rank times market cap.
- Nano caps follow NV: the smallest stocks that together make up 1% of total market cap. Micro caps are below the NYSE 20th percentile.
- Turnover in the NV tables is the average of purchases and sales per year, as in NV.
- Trading cost = dollars traded x half the estimated spread. Missing spreads are filled with the median of stocks in the same size decile that month.
- Abdi-Ranaldo spreads give lower costs than NV report. NV's method is built on Hasbrouck's Gibbs estimates, so `nv_test4b` redoes the costs with those for 1968-2009 (the years they cover). Gibbs costs for BAB come out about 50% higher, close to what NV's numbers imply for the same years.
- t-stats use the same standard errors as the papers: plain OLS where they don't say (NV's published t-stats turn out to be plain OLS, see `nv_tstats_nw_vs_ols`), White's for FP Table 9, Newey-West with 60 lags for NV test 3d and the TED tests. FP5 = Carhart + Pastor-Stambaugh traded liquidity factor (starts 1968). FF5/FF6 start in July 1963.
- Treasury buckets are par bonds priced off the Fed curve at the middle of each CRSP maturity bucket (we don't have CRSP Treasuries). Bond betas use monthly data like FP and are not shrunk.
- The TED spread data start in January 1986 (FP's start in December 1984) and end in January 2022. After 2012 the TED tests use 12 Newey-West lags instead of 60 because the sample is short.
