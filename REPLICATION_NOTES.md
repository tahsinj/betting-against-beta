# Replication notes

What we took from each paper, how we implemented it, what we left out, and how our
numbers compare to the published ones. The README covers how to run the code; this
file is for checking the finance side.

Papers:

- **FP** = Frazzini and Pedersen (2014), "Betting against beta", JFE 111(1).
- **NV** = Novy-Marx and Velikov (2022), "Betting against betting against beta", JFE 143(1).
  We compare against the published version. An earlier 2018 working paper used a
  sample ending in 2017 and has slightly different numbers.

All returns and alphas below are in % per month. t-stats are in brackets. They use the
same standard errors as the papers: plain OLS unless the paper says otherwise, White's for
FP Table 9, and Newey-West with 60 lags for NV test 3d and the TED tests.

## 1. Sample periods

| Part | Period | Months | Why |
|---|---|---|---|
| FP replication (step 4) | Jan 1931 - Mar 2012 | 975 | FP's US sample ends March 2012. Betas need about 3 years of daily data first, so our first portfolios are in the early 1930s. |
| FP five-factor alphas | Jan 1968 - Mar 2012 | 531 | The Pastor-Stambaugh liquidity factor starts in 1968. |
| NV tests (step 5) | Jan 1968 - Dec 2019 | 624 | NV's published sample. FF5 factors need to start after July 1963. |
| Gibbs cost check (step 5) | Jan 1968 - Dec 2009 | 504 | Hasbrouck's estimates stop in 2009. |
| Post-publication (step 6) | Apr 2012 - Dec 2025 | 165 | Everything after FP's sample. This is our own extension, not from either paper. |
| Treasury BAB (step 7) | Jul 1964 - Mar 2012 | 573 | FP's Treasury sample is 1952 - Mar 2012, but the Fed yield curve we use starts in June 1961 and the correlations need 3 years first. |
| Treasury BAB after FP (step 7) | Apr 2012 - Dec 2025 | 165 | Our extension. |
| Treasury BAB on CRSP indexes (step 7) | Jan 1952 - Mar 2012, Apr 2012 - Dec 2024 | 723, 153 | Robustness check. Same start as FP. CRSP's indexes end in Dec 2024. |
| FP TED tests (step 8) | Jan 1986 - Mar 2012 | 314 | FP start in Dec 1984. Our TED data (Fed H.15 via WRDS) start in Jan 1986. |
| NV TED test (step 8) | Jan 1986 - Dec 2019 | 408 | Same as NV Table 4. |
| TED tests after FP (step 8) | Apr 2012 - Jan 2022 | 118 | Our extension. Stops when the TED data end. Regressions that only use the volatility ratio run to Dec 2025 (165 months). |
| TED tests on Treasury BAB (step 8) | same as the three rows above | | Our extension. |
| SOFR spread tests, stocks and Treasuries (step 8) | May 2018 - Dec 2025 | 92 | Our extension. SOFR starts in April 2018, so regressions that use last month's spread start in May. Regressions that only use the volatility ratio include April 2018 (93 months). |

The dates are set in `helpers.py` (`FP_START`, `FP_END`, `NV_START`, `NV_END`, `POST_START`, `POST_END`),
plus `BOND_START` in step 7 and `TED_START` in step 8.

## 2. Data

- CRSP daily and monthly stock files (new CIZ format) from WRDS, US common stocks on
  NYSE, AMEX and NASDAQ (`pull_wrds_data.py`). Monthly returns include delisting returns.
- Fama-French 3 factors and momentum (UMD), Fama-French 5 factors, and the
  Pastor-Stambaugh traded liquidity factor, all from WRDS.
- AQR's maintained US BAB factor (AQR data library), only used to check our BAB.
- Hasbrouck's Gibbs effective cost estimates, only used for the cost robustness check.
- The Fed's zero-coupon Treasury yield curve (Gurkaynak, Sack and Wright 2007), used to
  build the Treasury maturity buckets in step 7. FP use the CRSP Fama bond portfolios
  from the CRSP Treasury database, which our WRDS subscription doesn't include.
- CRSP's monthly Treasury indexes (`crsp.mcti` on WRDS, which our subscription does
  include), only used to check the Treasury BAB in step 7.
- SOFR, the 3-month and 4-week T-bill rates and the Fed's rate on bank reserves (IOER,
  then IORB from July 2021), daily from FRED, for the SOFR version of the TED tests.
- The daily TED spread (3-month LIBOR minus 3-month T-bill) from the Fed's H.15 rates
  on WRDS. It runs from 1986 to January 2022, when the Fed stopped its LIBOR based
  series while LIBOR was being phased out (3-month US dollar LIBOR itself ran until June 2023).

## 3. Frazzini and Pedersen (2014)

### Implemented

| FP | What it is | Our code |
|---|---|---|
| Sec 3.1, eq. 14 | Beta = correlation x (stock vol / market vol). Vol: 1 year of daily log returns (at least 120 days). Correlation: 5 years of overlapping 3-day log returns (at least 750 days). | `step1_betas.py` |
| Sec 3.1, eq. 15 | Shrink betas toward the cross-sectional mean, which FP set to 1: 0.6 x estimate + 0.4 x 1 | `step1_betas.py` |
| Sec 3.2, eq. 16-17 | BAB: rank stocks on beta, weight by distance of the rank from the average rank, scale the low-beta leg up and the high-beta leg down to a beta of 1, long low minus short high. Rebalanced monthly. | `step3_portfolios.py` |
| Table 3 | 10 beta deciles (NYSE breakpoints, equal weighted) plus BAB: returns, alphas (CAPM, FF3, Carhart, + liquidity), ex ante and realized betas, vol, Sharpe | `step4_replication.py`, `table1_deciles_1931_2012` |
| Table 3 (BAB column), Table B1 | BAB factor regressions | `table2_bab_regressions_1931_2012` |
| AQR data | Correlation of our BAB with AQR's BAB | `table3_aqr_comparison`, `fig2_bab_vs_aqr` |
| Sec 4.2, Table 6 | BAB across seven Treasury maturity buckets (see below for how we build them) | `step7_treasury_bab.py`, `bonds_table6_treasury_bab` |
| Sec 5.2, Table 9 cols 1-2 | BAB returns on the lagged TED level and the change in TED | `step8_ted_spread.py`, `ted_fp_table9` |
| Sec 6, Table 10 Panels A and D | Beta dispersion and BAB's market beta in low / medium / high TED volatility months | `ted_fp_table10a_dispersion`, `ted_fp_table10d_conditional_beta` |

Extra things we report that FP don't: value weighted deciles (`table1b_deciles_vw_1931_2012`)
and the long and short legs of BAB separately (`table2b_bab_legs_1931_2012`).

### FP Table 3 vs ours

| | FP | Ours |
|---|---|---|
| BAB excess return | 0.70 [7.12] | 0.77 [7.23] |
| BAB CAPM alpha | 0.73 [7.44] | 0.81 [7.55] |
| BAB FF3 alpha | 0.73 [7.39] | 0.81 [7.56] |
| BAB Carhart alpha | 0.55 [5.59] | 0.60 [5.69] |
| BAB five-factor alpha | 0.55 [4.09] | 0.62 [4.22] |
| BAB realized beta | -0.06 | -0.06 |
| BAB volatility (%/yr) | 10.75 | 11.51 |
| BAB Sharpe ratio | 0.78 | 0.80 |
| P1 (low beta) excess return | 0.91 | 1.01 |
| P10 (high beta) excess return | 0.97 | 1.14 |
| P1 / P10 CAPM alpha | 0.52 / -0.10 | 0.58 / -0.08 |
| P1 / P10 ex ante beta | 0.64 / 1.70 | 0.61 / 1.77 |
| P1 / P10 realized beta | 0.67 / 1.85 | 0.65 / 1.89 |
| P1 / P10 Sharpe ratio | 0.70 / 0.28 | 0.79 / 0.32 |
| Correlation with AQR's BAB, 1931-2012 | | 0.971 |

The pattern matches FP: flat average returns across deciles, alphas falling from
low to high beta, Sharpe ratios falling, BAB with a large alpha and near zero beta.
Our decile returns are about 0.1% per month higher across the board. A likely reason
is that our sample starts in 1931 while FP's starts as soon as betas are available,
so FP include more of the 1929-1931 crash. Our t-stats are close to FP's.

### FP Table 6 (Treasuries) vs ours

FP use the CRSP Fama bond portfolios. We don't have CRSP Treasuries, so each bucket is
a par coupon bond priced off the Fed's fitted yield curve, with maturity in the middle
of the bucket (6 months, 1.5 years, ..., 7.5 years, and 15 years for the "over 10
years" bucket). Its return is the change in its price over the month plus the coupon.
Betas use FP's rule for monthly data (1-year vol, 5-year correlation, at least 12 and
36 months) against the equal weighted bond market, as in FP.

A few things to know:
- **No shrinkage for bonds.** FP's ex ante beta of 0.14 for the shortest bucket is impossible
  if betas are shrunk 0.6 / 0.4 toward 1 (the lowest possible value would be 0.4). With
  shrinkage the hedge breaks and BAB gets a beta of about -0.8. So bond betas are not shrunk.
- **15 years for the last bucket.** Its volatility (10.2%) is closest to FP's P7 (9.3%).
  A 20-year bond is more volatile and has a much higher Sharpe ratio than FP's P7.
- The Fed curve only goes out to 7 years before the early 1970s, so P6 and P7 start
  in 1971-72. FP's P7 is also missing from 1962 to 1971.

| | FP | Ours |
|---|---|---|
| BAB excess return | 0.17 [6.26] | 0.18 [5.82] |
| BAB alpha (on the bond market) | 0.16 [6.18] | 0.18 [5.73] |
| BAB realized beta | 0.01 | 0.01 |
| BAB volatility / Sharpe | 2.43 / 0.81 | 2.60 / 0.84 |
| Excess return P1 ... P7 | 0.05, 0.09, 0.11, 0.13, 0.13, 0.16, 0.24 | 0.05, 0.10, 0.13, 0.15, 0.17, 0.26, 0.30 |
| Alpha P1 ... P7 | 0.03, 0.03, 0.02, 0.01, -0.01, -0.02, -0.07 | 0.03, 0.03, 0.01, 0.00, -0.01, -0.02, -0.08 |
| Ex ante beta P1 ... P7 | 0.14, 0.45, 0.74, 0.98, 1.21, 1.44, 2.24 | 0.11, 0.44, 0.74, 0.99, 1.21, 1.61, 2.22 |
| Realized beta P1 ... P7 | 0.16, 0.48, 0.76, 0.98, 1.17, 1.44, 2.10 | 0.13, 0.47, 0.74, 0.96, 1.15, 1.55, 2.09 |
| Volatility P1 ... P7 | 0.81, 2.07, 3.18, 3.99, 4.72, 5.80, 9.26 | 0.78, 2.25, 3.39, 4.32, 5.10, 7.16, 10.18 |
| Sharpe P1 ... P7 | 0.73, 0.50, 0.43, 0.40, 0.34, 0.32, 0.31 | 0.82, 0.52, 0.45, 0.42, 0.40, 0.43, 0.35 |

Very close, except P6 (our 7.5-year bond is riskier than the average bond in FP's
5-10 year bucket). Alphas fall with maturity and the short end has the best Sharpe
ratio, as in FP.

### Check: the same test on CRSP's Treasury indexes

Our WRDS subscription doesn't have FP's Fama bond portfolios, but it does have CRSP's
monthly Treasury indexes (`crsp.mcti`): the return on the real Treasury bond closest to
1, 2, 5, 7, 10, 20 and 30 years to maturity. They are not FP's buckets (nothing shorter
than a year, and one bond per maturity), but they are real bond prices and start in
1941, so this version can start in January 1952 like FP. Betas and rank weights are the
same as above (`bonds_table6_crsp_indexes`, `bonds_table6_crsp_indexes_post_2012`).

| | FP (1952-2012) | CRSP indexes (1952-2012) | Fed curve (1964-2012) |
|---|---|---|---|
| BAB excess return | 0.17 [6.26] | 0.21 [4.88] | 0.18 [5.82] |
| BAB alpha (on the bond market) | 0.16 [6.18] | 0.21 [4.84] | 0.18 [5.73] |
| BAB realized beta | 0.01 | 0.01 | 0.01 |
| BAB volatility / Sharpe | 2.43 / 0.81 | 3.97 / 0.63 | 2.60 / 0.84 |
| Alpha, shortest ... longest | 0.03 ... -0.07 | 0.06 [5.15] ... -0.09 [-2.46] | 0.03 ... -0.08 |

- Same result on real bonds: alphas fall with maturity and BAB has a large alpha with
  a beta of zero. BAB is more volatile here, likely because the shortest index is a
  1-year bond (FP's and ours are around 6 months) and each index is a single bond.
- On the months both versions share, the two BABs have a correlation of 0.77 before
  2012 and 0.91 after, and the two bond markets 0.96 and 0.98 (`bonds_crsp_vs_fed_curve`).
- After 2012 BAB is not significant in either version: 0.10 [0.82] on the CRSP indexes,
  0.08 [1.09] on the Fed curve (Apr 2012 - Dec 2024).

So the Fed curve version stays the main one because it copies FP's buckets, and the
CRSP indexes show the result isn't caused by building bonds off a fitted curve.

### FP Tables 9 and 10 (TED spread) vs ours

| | FP | Ours |
|---|---|---|
| Table 9 (1): lagged TED | -0.025 [-5.24] | -0.026 [-4.62] |
| Table 9 (1): change in TED | -0.019 [-2.58] | -0.023 [-2.35] |
| Table 9 (2): lagged TED / change in TED | -0.038 [-4.78] / -0.035 [-4.28] | -0.027 [-4.16] / -0.033 [-3.42] |
| Table 9 (2): beta spread | 0.011 [0.76] | 0.040 [2.70] |
| Table 9 (2): market return | -0.372 [-4.40] | -0.232 [-3.05] |
| Table 10A: std of betas, low / high TED vol | 0.34 / 0.29 | 0.34 / 0.33 |
| Table 10A: high minus low (std, MAD, interquintile) | -0.05 [-2.71], -0.04 [-2.43], -0.05 [-1.66] | -0.01 [-0.29], -0.00 [-0.26], -0.00 [-0.06] |
| Table 10D CAPM: alpha | 1.06 [3.61] | 0.97 [2.89] |
| Table 10D CAPM: BAB beta, low / mid / high TED vol | -0.46 / -0.19 / -0.01 | -0.25 / -0.44 / 0.05 |
| Table 10D CAPM: high minus low | 0.45 [3.01] | 0.29 [1.89] |
| Table 10D four factors: high minus low | 0.40 [4.56] | 0.27 [1.77] |

Table 9 replicates well. Our column 2 leaves out two of FP's controls (lagged
inflation and a short-volatility strategy) that we don't have data for, which
probably explains why the other coefficients differ. **Table 10A does not replicate**:
in our data the spread of FP-betas is about the same in high and low TED volatility
months. Table 10D goes the same way as FP but is weaker and not significant at 5%. Both
are relevant for NV's argument (section 4 below), which says this evidence comes from
the bias in FP-betas rather than funding constraints.

NV's Appendix F Table F1 checks the same thing with regressions instead of the three
TED volatility groups: the cross-sectional std (and mean absolute deviation) of all
stocks' FP-betas on lagged TED volatility, the TED level and the volatility ratio
(`ted_nv_tablef1a_beta_std`, `ted_nv_tablef1b_beta_mad`, 1986-2019, NW 60 lags). They
don't find a significant effect of TED volatility either, and our numbers match theirs:

| Table F1 panel A (std of FP-betas) | NV (2022) | Ours |
|---|---|---|
| (1) TED vol, adj. R2 | -0.01 [-1.29], 1.5% | -0.012 [-1.90], 2.4% |
| (2) TED level, adj. R2 | -0.02 [-4.19], 9.7% | -0.022 [-4.15], 9.5% |
| (4) vol ratio, adj. R2 | -0.05 [-4.22], 57.7% | -0.053 [-4.57], 55.0% |
| (5) TED vol, controlling for vol ratio | 0.00 [0.38] | 0.005 [0.94] |

So the Table 10A failure isn't just us. Once the volatility ratio is in, neither TED
measure explains anything.

### Not implemented

- International equities (FP Table 4, 20 countries) and the other asset classes:
  corporate bonds / credit (Table 7: Barclays indices, not available to us), equity
  index, country bond, currency and commodity futures (Table 8).
- The international and all-asset parts of Tables 9 and 10 (columns 3-6, Panels B, C,
  E, F), and the two controls in Table 9 column 2 mentioned above.
- FP Table 11 (do mutual funds and individual investors hold high beta stocks, and
  LBO firms and Berkshire Hathaway low beta stocks?). Needs holdings data.
- Robustness tables in FP's appendix (other beta windows, size and period splits,
  idiosyncratic volatility controls, FP's own "value weighted" BAB in online appendix Table B9).
- The theory (Propositions 1-4). This goes in the report, not the code.

## 4. Novy-Marx and Velikov (2022)

### Implemented

| Our test | NV section / table | What it checks | Output |
|---|---|---|---|
| Test 1 | Sec 2.1, Fig 2, Table C.8 | FP's rank weighting vs simple sorts: equal and value weighted bottom/top thirds by beta, and NV's rank x market cap weights | `nv_test1_weighting` |
| Test 1b | Sec 2.2, Fig 3, Table C.9 | Directly hedged BAB: the dollar-neutral low minus high beta strategy hedged by buying the equal or value weighted market with borrowed money, instead of FP's leverage | `nv_test1b_directly_hedged`, `nv_test1b_spanning`, `fig8_directly_hedged_bab` |
| Test 2 | Sec 3, Table 1, footnote 13 | How many BAB dollars go into nano caps (smallest stocks making up 1% of market cap) and into each NYSE size decile | `nv_test2_small_stock_exposure`, `nv_test2b_holdings_by_size_decile`, `fig3_nano_caps` |
| Test 3a | Sec 4 (and FP's ex ante vs realized beta) | Ex ante vs realized betas of BAB's two legs | `nv_test3a_leg_betas` |
| Test 3b | Appendix D, Fig D.12 | BAB built from plain OLS betas instead of FP betas. Both NV's version (5-year OLS on 3-day returns) and ours (1-year daily OLS, harsher) | `nv_test3b_ols_beta_bab`, `nv_test3b2_bab_vs_ols_bab` |
| Test 3c | (our addition) | Do FP betas forecast next year's beta better than OLS betas, stock by stock? | `nv_test3c_beta_forecasts` |
| Test 3f | Sec 4.1, Fig 5 | Realized beta spread from sorting stocks into 2 / 3 / 5 / 10 portfolios on four of NV's six estimators (FP, OLS 1-day, OLS 3-day, Dimson) | `nv_test3f_beta_sort_spreads` |
| Test 3d | Sec 4.3, Fig 8 | The market's value weighted FP-beta (should be exactly 1) and how it moves with log(1y market vol / 5y market vol) | `nv_test3d_market_fp_beta`, `fig6_market_fp_beta` |
| Test 3g | (our addition, related to Sec 4.3 and Fig 7) | Elasticity of each stock's log(1y vol / 5y vol) to the market's: why the FP-beta moves with the vol ratio | `nv_test3g_vol_elasticity` |
| Test 3e | Sec 5, Table 5 specs 1-3 | BAB regressed on current and lagged market returns, and market x vol ratio | `nv_test3e_bab_lagged_beta` |
| Test 4 | Sec 3.1, Table 2 (total only), Fig 4, Table C.10 | Turnover, trading costs, net returns, net FF5 and FF6 alphas | `nv_test4_transaction_costs`, `fig4_net_of_costs` |
| Test 4b | (our addition) | Same costs with Hasbrouck's Gibbs estimates, 1968-2009 | `nv_test4b_costs_gibbs_1968_2009` |
| Test 5 | Sec 2.1, Tables C.7 and C.8 | Is BAB explained by profitability (RMW) and investment (CMA)? FF3 / FF5 / FF6 regressions | `nv_test5_bab_ff6`, `nv_test5b_value_bab_ff6`, `nv_test5c_net_bab_ff6`, `nv_test5d_net_value_bab_ff6` |
| t-stats | Tables C.7 and C.8 | Our plain OLS t-stats next to Newey-West ones and NV's | `nv_tstats_nw_vs_ols` |
| TED test | Sec 4.4, Table 4 | Does TED volatility predict the FP-beta spread between BAB's legs (Panel A), and the legs' realized beta spread (Panel B)? | `step8_ted_spread.py`, `ted_nv_table4a_fp_beta_spread`, `ted_nv_table4b_realized_beta_spread` |
| TED test F1 | Appendix F, Table F1 | Same as Panel A but on the std / mean absolute deviation of all stocks' FP-betas (see section 3, FP Tables 9 and 10) | `ted_nv_tablef1a_beta_std`, `ted_nv_tablef1b_beta_mad` |

### NV numbers vs ours (1968-2019)

| | NV | Ours | Our table |
|---|---|---|---|
| BAB mean | 1.05 [7.69] | 1.03 [7.60] | test1 |
| BAB Sharpe ratio | 1.07 | 1.05 | test1 |
| Equal weighted thirds: mean | 1.02 [7.53] | 1.00 [7.46] | test1 |
| Correlation of BAB with equal weighted thirds | 99.6% | 99.7% | test1 |
| Value weighted thirds: mean | 0.55 [3.47] | 0.55 [3.51] | test1 |
| Value weighted thirds: Sharpe | 0.48 | 0.49 | test1 |
| Value weighted thirds: FF5 / FF6 alpha | 0.24 [1.68] / 0.14 [0.96] | 0.25 [1.77] / 0.15 [1.01] | test5b |
| Value weighted thirds: RMW / CMA loading | 0.44 / 0.55 | 0.44 / 0.55 | test5b |
| Value weighted thirds net of costs: CAPM / FF5 / FF6 alpha | - | 0.59 [3.91] / 0.17 [1.19] / 0.06 [0.43] | test5d |
| BAB FF3 alpha | 0.94 [7.05] | 0.91 [6.95] | test5 |
| BAB FF5 alpha | 0.65 [5.11] | 0.63 [5.02] | test5 |
| BAB FF6 alpha | 0.51 [4.13] | 0.48 [3.96] | test5 |
| BAB RMW / CMA loading (FF5) | 0.56 / 0.39 | 0.57 / 0.42 | test5 |
| BAB dollars in nano caps | $1.05 | $1.05 | test2 |
| Smallest NYSE decile, long / short (cents per $1) | 94.6 / 26.1 | 94.4 / 26.0 | test2b |
| Total long / short (cents per $1) | 156.4 / 72.5 | 156.3 / 72.5 | test2b |
| Market FP-beta, mean / std | 1.046 / 0.094 | 1.046 / 0.094 | test3d |
| Slope of market FP-beta on log vol ratio | -0.33 [-4.77], R2 48% | -0.18 [-4.23], R2 36% | test3d |
| BAB market beta (Table 5 spec 1) | -0.06 [-1.93] | -0.06 [-2.09] | test3e |
| BAB on market lag 1 / lag 2 | 0.16 / 0.12 | 0.16 / 0.11 | test3e |
| Market x vol ratio (spec 3) | -0.13 [-4.61] | -0.10 [-3.17] | test3e |

**Vol elasticity (test 3g, ours).** The FP-beta uses 1-year volatilities and a 5-year
correlation. If each stock's 1y/5y vol ratio moved one for one with the market's, that
mix wouldn't matter. We regress the monthly change in each stock's log(1y vol / 5y vol)
on the change in the market's, with stock fixed effects and Driscoll-Kraay t-stats (12 lags):

| Sample | gamma | within R2 |
|---|---|---|
| 1968-2019 | 0.312 [14.81] | 5.9% |
| 1931 - Mar 2012 | 0.320 [17.54] | 6.6% |
| Apr 2012 - 2025 | 0.350 [6.60] | 17.3% |

Winsorizing the stock side at 1% / 99% each month gives the same gamma (0.308 for
1968-2019). So when the market's ratio rises 1%, a stock's only rises about 0.3%, and
its 1-year vol relative to the market's falls about 0.7% against the 5-year version.
FP-betas are pushed down when market vol jumps, which is NV's explanation for the
market FP-beta moving with the vol ratio. NV's own number (Sec 4.3, Fig 7) is a
different regression: annual average stock vol as a multiple of market vol has an
elasticity of -0.64 to market vol. Our 1 - gamma = 0.69 is in line with it, but it's
not the same test.
| Turnover (%/yr, avg of buys and sells) | 214.4 | 210.4 | test4 |
| Trading cost: BAB | 0.58 | 0.40 | test4 |
| Trading cost: BAB without smallest NYSE decile | 0.22 | 0.16 | test4 |
| Trading cost: rank x cap BAB | 0.08 | 0.06 | test4 |
| Net mean: BAB | 0.47 [3.35] | 0.63 [4.60] | test4 |
| Net mean: rank x cap BAB | 0.42 [2.82] | 0.45 [2.98] | test4 |
| Net FF5 alpha: BAB | 0.17 [1.32] | 0.24 [1.86] | test4 |

Trading costs, 1968-2009 only (test 4b). NV don't report this period directly, so the
NV column is backed out from their full sample and 2010-2019 numbers:

| | Abdi-Ranaldo (ours) | Gibbs (ours) | Implied by NV |
|---|---|---|---|
| BAB | 0.45 | 0.68 | about 0.68 |
| BAB without smallest NYSE decile | 0.18 | 0.24 | about 0.25 |
| rank x cap BAB | 0.07 | 0.08 | about 0.09 |

Test 1b, directly hedged BAB (NV Sec 2.2, Fig 3, Table C.9). We keep BAB's dollar-neutral
low minus high beta strategy (r_L - r_H) and hedge it by buying the market with borrowed
money. The amount is minus the strategy's market beta over the past 12 months of daily
returns, a Dimson beta with two lags, as in NV footnote 12 and Table C.9. The daily leg
returns come from step 3. The EW market is all CRSP common stocks, the VW market is
the Fama-French market factor.

| | NV | Ours |
|---|---|---|
| Hedged with EW market: mean | 0.99 [8.99] | 0.97 [8.92] |
| Hedged with EW market: volatility / Sharpe | 9.5 / 1.25 | 9.45 / 1.24 |
| Hedged with EW market: correlation with BAB | 90.2% | 90% |
| Hedged with EW market: FF5 / FF6 alpha | 0.71 [6.51] / 0.62 [5.75] | 0.69 [6.40] / 0.60 [5.60] |
| Hedged with VW market: mean | 0.80 [5.85] | 0.78 [5.73] |
| Hedged with VW market: Sharpe | 0.81 | 0.79 |
| Hedged with VW market: correlation with BAB | 71.6% | 71% |
| Hedged with VW market: FF5 / FF6 alpha | 0.57 [4.95] / 0.40 [3.66] | 0.55 [4.82] / 0.37 [3.45] |
| EW version on BAB: alpha, loading, R2 | 0.23 [4.56], 0.73, 81.3% | 0.23 [4.54], 0.73, 80.8% |
| VW version on BAB: alpha, loading, R2 | 0.05 [0.48], 0.72, 51.2% | 0.04 [0.45], 0.72, 50.4% |
| BAB on EW version: alpha, loading | -0.06 [-0.93], 1.12 | -0.06 [-0.89], 1.11 |
| BAB on VW version: alpha, loading | 0.48 [4.87], 0.71 | 0.48 [4.89], 0.70 |

This replicates almost exactly. NV's point: hedging with the EW market gives back BAB
(90% correlation, and BAB has no alpha over it), so FP's leverage is really an equal
weighted market hedge in disguise, because the stocks BAB levers up are rank weighted,
which is close to equal weighted. Hedging with the VW market, which is what FP's theory
implies, drops the Sharpe ratio from 1.05 to 0.79, and BAB keeps an alpha of 0.48 [4.89]
over that version. The hedge is about $0.80 of the market per $1 long and $1 short.

Test 3b, NV's version (BAB built from 5-year OLS betas on 3-day returns, Appendix D):

| | NV | Ours |
|---|---|---|
| Correlation with BAB | 94.7% | 94.7% |
| Sharpe ratio, BAB / OLS version | 1.07 / 1.05 | 1.05 / 1.04 |
| Alpha of one on the other, alone or with FF6 | not significant | -0.01 to 0.07, t below 1.6 |

Our own version (1-year daily OLS) has a realized beta of 0.28 [5.78] and is only
64% correlated with BAB. NV's version has a realized beta of -0.09, like BAB.

Test 3f, realized high minus low beta spread (NV Fig 5). NV give numbers for their best
and worst estimators only:

| | 2 portfolios | 10 portfolios |
|---|---|---|
| NV: Dimson (best) | 0.54 | 1.21 |
| NV: Welch (worst, not in our code) | 0.48 | 1.06 |
| Ours, value weighted: Dimson / FP / OLS 3-day / OLS 1-day | 0.51 / 0.50 / 0.51 / 0.47 | 1.20 / 1.19 / 1.17 / 1.02 |
| Ours, equal weighted: Dimson / FP / OLS 3-day / OLS 1-day | 0.56 / 0.59 / 0.56 / 0.54 | 1.14 / 1.24 / 1.15 / 1.10 |

Same story as NV: all the estimators give similar spreads, and 1-day OLS (no fix for
non-synchronous trading) is the worst. With value weights Dimson is slightly ahead of
FP, as in NV. With equal weights FP is slightly ahead. NV don't say which weights they
use.

t-stats (`nv_tstats_nw_vs_ols`). Plain OLS t-stats match NV almost exactly, so NV
appear to use ordinary OLS standard errors. That is why our tables use plain OLS too.
Newey-West t-stats are lower but tell the same story, except for value weighted BAB,
which is insignificant either way:

| | NV | Ours, plain OLS | Ours, Newey-West (6 lags) |
|---|---|---|---|
| BAB mean | 7.69 | 7.60 | 5.93 |
| BAB FF3 / FF5 / FF6 alpha | 7.05 / 5.11 / 4.13 | 6.95 / 5.02 / 3.96 | 5.51 / 3.91 / 2.96 |
| Equal weighted thirds FF5 / FF6 alpha | 4.94 / 3.95 | 4.88 / 3.81 | 3.84 / 2.86 |
| Value weighted thirds FF5 / FF6 alpha | 1.68 / 0.96 | 1.77 / 1.01 | 1.65 / 0.90 |

NV Table 4 (TED spread, 1986-2019). Predictors are lagged one month and scaled to
mean 0, std 1. Newey-West with 60 lags, as NV.

| | NV | Ours |
|---|---|---|
| A: FP-beta spread, intercept | 0.74 | 0.74 |
| A (1): TED vol | -0.02 [-1.14] | -0.02 [-1.79] |
| A (2): TED level, adj. R2 | -0.04 [-3.93], 8.0% | -0.04 [-3.90], 7.9% |
| A (3): TED vol / TED level | 0.06 [1.99] / -0.09 [-3.22] | 0.03 [1.05] / -0.06 [-2.44] |
| A (4): log vol ratio, adj. R2 | -0.12 [-4.38], 64.3% | -0.12 [-4.73], 60.3% |
| A (5)-(6): TED vol / TED level with vol ratio | 0.01 [0.75] / 0.00 [0.10] | 0.02 [1.40] / 0.01 [0.72] |
| B: realized spread, intercept | 0.84 | 0.84 |
| B (1): TED vol | -0.05 [-2.61] | -0.05 [-1.67] |
| B (2): TED level | -0.06 [-1.63] | -0.06 [-1.68] |
| B (3): log vol ratio | 0.06 [1.93] | 0.04 [1.18] |
| B (4): FP-beta spread | -0.05 [-1.64] | -0.05 [-1.58] |
| B (5): lagged realized spread, adj. R2 | 0.18 [5.51], 26.8% | 0.19 [7.07], 30.3% |

This matches NV closely. The market volatility ratio explains most of the variation
in the FP-beta spread (mechanically, because it is in the FP-beta formula), but
neither it nor the TED spread predicts the spread in betas the legs actually have
the next month. Only last month's realized spread does. For Panel B, each leg's daily
return uses the leg's start-of-month weights, and its one-month beta is a Dimson beta
(today's plus yesterday's market return) from that month's daily returns.

### Differences from NV worth knowing

- **Spread measure.** Our main cost numbers use Abdi and Ranaldo (2017) spreads from
  daily high/low/close prices, because Hasbrouck's public Gibbs file stops in 2009 and we
  need costs up to 2025. NV (2022) don't name their spread measure. They only say costs
  follow Novy-Marx and Velikov (2016, "A taxonomy of anomalies and their trading costs").
  Section 2 of that paper uses Hasbrouck's (2009) Gibbs effective spreads (their estimates
  cover 1963-2013) and fills in stocks without an estimate with the nearest stock in size
  and idiosyncratic volatility rank. We fill missing Gibbs and Abdi-Ranaldo estimates with
  the median of the stock's size decile (all stocks) that month instead. With Gibbs estimates our
  costs line up with NV (table above), so the gap in test 4 is down to the spread measure.
  NV (2022) don't say how they get costs for 2014-2019.
- **Net alpha.** NV's net alpha is a "generalized alpha" that also charges trading
  costs on the factors. Ours is a plain regression of net BAB returns on the normal
  (gross) factors. Same conclusion (not significant), but not the same number.
- **Test 3b.** We now run both versions. NV's (5-year OLS betas on 3-day returns,
  shrunk like FP) matches their numbers. Ours (1-year OLS on daily returns) is a harsher
  test of non-synchronous trading: the daily OLS betas of small stocks are too low, so
  BAB built on them ends up with a realized beta of 0.28 instead of about zero.
- **Test 3c / 3f.** Test 3f is NV's Fig 5 method. Test 3c is our own extra check (how well
  each estimate forecasts the stock's beta over the next 12 months). We do four of
  NV's six estimators. Vasicek and Welch are left out.
- **Test 3d slope.** We match the mean and std of the market FP-beta exactly, but get a
  smaller slope on the vol ratio. NV's 2018 draft reported -0.21, so they changed
  something between versions that we can't see. We tried a couple of other vol ratio
  definitions without closing the gap.
- **t-stats.** We use the same standard errors as the papers. NV don't say which ones
  they use for most tables, but `nv_tstats_nw_vs_ols` shows their numbers are plain OLS
  t-stats, and FP don't say either for Tables 3 and 6. Where a paper does say (Newey-West
  with 60 lags for NV test 3d and the TED tests, White's for FP Table 9), we do the same.
  Newey-West with 6 lags gives lower t-stats (table above), which is worth a sentence in
  the report as a robustness check.

### Not implemented

- Simple beta arbitrage (Table 5 specs 4-6, Fig 9, Table C.7 specs 6-10).
- Hedging bias regressions on the market, the BAB legs and the 25 size/value portfolios (Table 3).
- Volatility and correlation facts (Fig 7), the Vasicek and Welch beta estimators
  (Fig 5), and the beta bias figure and appendix (Fig 6, Appendix E).
- Generalized alpha (Novy-Marx and Velikov 2016, Table C.10). It needs the trading cost
  of each Fama-French factor, which means rebuilding the factors from Compustat.
- Turnover by size decile (Table 2). We only report total turnover.
- Rank vs equal weighting for value and momentum (Appendix B).

## 5. Our extension: after FP's sample (step 6)

Not from either paper. We split 1968 - Mar 2012 and Apr 2012 - Dec 2025 and compare
BAB, BAB net of costs, value weighted thirds, rank x cap BAB (gross and net), NV's
directly hedged BAB (from step 5) and AQR's BAB (`post_table1_before_after`, `post_table2_change_in_mean`, `fig5_post_publication`,
decile tables `post_table3_deciles_ew_2012_2025` and `_vw_`).

| Apr 2012 - Dec 2025 | Mean | FF6 alpha |
|---|---|---|
| BAB (ours) | 0.72 [3.49] | 0.61 [3.19] |
| BAB net of costs | 0.48 [2.28] | 0.39 [1.97] |
| Value weighted thirds | -0.04 [-0.11] | -0.22 [-0.83] |
| rank x cap BAB | -0.02 [-0.05] | -0.23 [-0.95] |
| Directly hedged, EW market | 0.71 [3.42] | 0.52 [2.57] |
| Directly hedged, VW market | 1.13 [4.37] | 0.75 [3.59] |
| AQR BAB | 0.52 [2.74] | 0.37 [2.07] |

The equal weighted version kept working after 2012, but the versions an investor
could realistically trade at size (value weighted, rank x cap) earned nothing. The
drop in the mean after 2012 is not statistically significant for any version
(`post_table2_change_in_mean`), partly because 165 months is a short sample.

The directly hedged BAB flips after 2012: the VW version, the weaker one before 2012
(0.67 [4.37] for 1968 - Mar 2012), is the strongest after. The two versions differ
only in which market they buy (about $0.8 of it), and after 2012 the VW market beat the
EW market by 0.38% a month (t = 1.68), after lagging it by 0.24% a month before. So
most of the gap (about 0.3 of the 0.42% a month) comes from large stocks beating small
ones after 2012, not from a stronger low beta effect. It still has a significant FF6
alpha, which is worth a sentence in the report but shouldn't be oversold.

### Long-only market portfolios (`post_table4_market_portfolios`)

Simple benchmarks: every stock in our CRSP universe, equally weighted or weighted by
last month's market cap, in excess of the T-bill (monthly series in
`data/market_returns.parquet`). Our VW market matches the Fama-French market factor
(correlation 1.00, same mean to 0.004% a month), which is another check on our universe.

| % per month | 1931 - Mar 2012 | 1968 - 2019 | 1968 - Mar 2012 | Apr 2012 - 2025 |
|---|---|---|---|---|
| Equal weighted: mean, Sharpe | 1.05 [4.36], 0.48 | 0.70 [2.96], 0.41 | 0.68 [2.54], 0.38 | 0.69 [1.54], 0.42 |
| Value weighted: mean, Sharpe | 0.65 [3.75], 0.42 | 0.53 [2.95], 0.41 | 0.44 [2.16], 0.33 | 1.06 [3.25], 0.88 |
| Value minus equal weighted | -0.40 [-3.55] | -0.17 [-1.34] | -0.24 [-1.69] | 0.38 [1.66] |

Small stocks beat large ones before 2012 and the reverse after. This is the VW-minus-EW
gap behind the directly hedged BAB flip above. (The 0.38 here has t = 1.66 instead of
1.68 because the VW market needs last month's cap, which drops a few stock-months.)

## 6. Our extension: NV style checks on Treasury BAB (step 7)

NV only look at stocks, so this is ours. Most of their points (nano caps, value
weighting, small-stock trading costs) don't apply to seven bond portfolios. The ones
that do (`bonds_nv_checks_fp_sample`, `bonds_nv_checks_post_2012`, `bonds_leg_betas`):

| | Jul 1964 - Mar 2012 | Apr 2012 - Dec 2025 |
|---|---|---|
| BAB (FP rank weights) mean | 0.18 [5.82] | 0.07 [1.09] |
| Equal weights in thirds mean | 0.21 [6.44] | 0.13 [1.52] |
| Dollars long / short per $1 of BAB | 3.86 / 0.59 | 9.42 / 0.45 |
| Most leverage in any month (long $) | 12.0 | 26.2 |
| Turnover (%/yr) | 113 | 426 |
| Break-even trading cost (bp per $ traded) | 97 | 10 |
| Break-even borrowing cost above the T-bill (bp/yr) | 67 | 10 |
| BAB realized bond beta | 0.01 | 0.15 |
| Correlation with stock BAB | 0.01 | -0.01 |

- **Weighting doesn't matter much** in bonds (rank vs equal weights in thirds, 98%
  correlated), unlike NV's point for stocks.
- **Costs are not the issue before 2012.** Treasury bid-ask spreads are a few basis
  points, far below the 97 bp break-even. What the strategy really needs is cheap
  leverage: about $4 of short-term bonds per $1.
- **After 2012 it stops working.** With rates near zero, short bonds barely move, so their
  betas go to almost zero and the leverage needed explodes (over 9x on average). The
  average return falls to 0.07 and isn't significant, and the hedge gets worse (beta 0.15).
- The "shortest vs longest bucket" version in the tables is a stress case. After 2012 it
  needs over 100x leverage, so its returns there mean nothing.

### Is Treasury BAB a curve steepener? (`bonds_curve_slope`)

BAB is long short bonds and short long bonds, with more dollars long, so it should gain
when the yield curve steepens. FP only control for the bond market. We add the monthly
change in the 2s10s slope (10-year minus 2-year zero yield from the Fed curve, in basis
points), and last month's slope level, demeaned so the alpha stays comparable (a
steepener earns more just from holding it when the curve is already steep). The Fed's
10-year yield starts in August 1971, so this starts in September 1971. BAB in % per
month, plain OLS t-stats:

| | Sep 1971 - Mar 2012 | Apr 2012 - Dec 2025 |
|---|---|---|
| Alpha, bond market only | 0.197 [5.40] | 0.071 [1.06] |
| R2, bond market only | 0.0% | 2.7% |
| Alpha, with 2s10s | 0.225 [9.54] | 0.101 [2.47] |
| Bond market | -0.183 [-9.56] | 0.393 [8.55] |
| Change in 2s10s (bp) | 0.024 [26.13] | 0.047 [16.64] |
| Lagged 2s10s level (bp, demeaned) | 0.0005 [2.37] | 0.0012 [2.48] |
| R2 | 58.7% | 64.3% |

- **Most of BAB's risk is a steepener bet.** A 100 bp steepening adds about 2.4% to BAB
  that month (4.6% after 2012, when the leverage is higher), and R2 goes from 0% to 58%.
- **But the slope doesn't explain the return.** The curve didn't steepen on average, so
  the alpha stays (and its t-stat goes up, since a lot of the noise is gone).
- The lagged slope level (carry) is significant (t about 2.4) but small: a curve 100 bp
  steeper than usual adds 0.05% a month before 2012. Without it the other numbers
  barely change (alpha 0.223, R2 58.3% before 2012).

### Carry and rolldown (`bonds_carry_means`, `bonds_carry_regressions`)

The slope change explains how BAB moves, not its average return. The other candidate
for the average return is carry and rolldown: if the curve stayed exactly where it is,
each bond would still earn its coupon (carry) and a price gain from rolling down to a
shorter maturity (rolldown). We reprice each bucket's bond a month later on the same
curve, subtract the T-bill rate for the holding month, and weight the buckets by BAB's
own positions (w_low / beta_L long, w_high / beta_H short). This is known at the end of
month t-1, so it is a prediction of the month t return. "Carry" is the coupon / 12 minus
funding, and rolldown is the rest.

| % per month | Jul 1964 - Mar 2012 | Apr 2012 - Dec 2025 | May 2018 - Dec 2025 |
|---|---|---|---|
| Realized BAB | 0.182 | 0.074 | -0.001 |
| Ex ante carry + rolldown | 0.180 | 0.227 | 0.064 |
| of which carry / rolldown | 0.135 / 0.046 | 0.167 / 0.060 | 0.091 / -0.028 |
| Same with SOFR instead of T-bill funding | | | 0.013 |
| Corr of carry + roll with lagged 2s10s level | 0.28 | 0.57 | 0.28 |

- **Before 2012, carry and rolldown account for all of BAB's average return** (0.180 vs
  0.182). Treasury BAB's "alpha" is what a levered position in short bonds earns if the
  curve doesn't move: short bonds yield more than the T-bill, and the curve was steep
  at the short end. Rates didn't move against it on average (forward rates didn't
  predict rate changes, the usual failure of the expectations hypothesis).
- **After 2012 the carry was there (0.23) but BAB only earned 0.07**, because the curve
  moved against it, mostly when short rates rose in 2022.

Regressions of BAB on the bond market, the 2s10s change and the carry (demeaned, so the
alpha is comparable with `bonds_curve_slope`):

| | Sep 1971 - Mar 2012 | Apr 2012 - Dec 2025 | 2018-2025, T-bill | 2018-2025, SOFR |
|---|---|---|---|---|
| Alpha | 0.226 [9.95] | 0.103 [2.56] | -0.013 [-0.26] | -0.013 [-0.26] |
| Change in 2s10s (bp) | 0.025 [27.72] | 0.050 [17.22] | 0.053 [15.97] | 0.052 [15.84] |
| Carry + roll t-1 (%) | 0.71 [6.36] | 0.48 [3.77] | 0.24 [1.54] | 0.14 [0.94] |
| R2 | 61.5% | 66.0% | 76.8% | 76.4% |

- Higher carry does predict higher BAB returns once the slope change is in (about 0.5-0.7
  of each extra 1% of carry shows up in the return). On its own (spec 1) it isn't
  significant, because the slope change noise swamps it.
- Adding the lagged 2s10s level as well (spec 3) leaves carry significant, and the level
  becomes insignificant (t 0.87 and 0.45): carry is the better version of that control.
- The alpha doesn't move because carry is demeaned. The means table above is the real
  test of how much of the premium is carry.
- SOFR funding gives the same answer as the T-bill (SOFR's sample is only 92 months).

## 7. Our extension: the TED tests after 2012 and on Treasury BAB (step 8)

Not from either paper. FP only use Treasuries inside their pooled "all assets"
regressions, and NV only look at stocks. Step 8 runs the same five tables again on
stocks after 2012 (`ted_*_post_2012`) and on the Treasury BAB from step 7, before and
after 2012 (`ted_bonds_*`). For bonds, "market" is the equal weighted bond market, the
dispersion is across the seven buckets' betas, the volatility ratio is 12 month / 60
month bond market volatility (matching the windows of the bond betas), and the realized
beta of each leg is a plain one-month beta from daily bond returns priced off the daily
Fed curve. After 2012 we use 12 Newey-West lags instead of 60 because the sample is short.

| | Stocks, FP / NV sample | Stocks, after 2012 | Bonds, FP / NV sample | Bonds, after 2012 |
|---|---|---|---|---|
| FP Table 9 (1): lagged TED | -0.026 [-4.62] | -0.036 [-1.57] | 0.001 [0.80] | 0.012 [2.18] |
| FP Table 9 (1): change in TED | -0.023 [-2.35] | -0.040 [-1.87] | 0.003 [1.66] | 0.019 [3.55] |
| FP Table 10A: std of betas, high minus low TED vol | -0.01 [-0.29] | -0.03 [-1.30] | -0.13 [-2.14] | -0.15 [-2.62] |
| FP Table 10D: BAB beta, high minus low TED vol | 0.29 [1.89] | 0.06 [0.33] | -0.13 [-1.02] | 0.06 [0.25] |
| NV Table 4A (1): TED vol on FP-beta spread | -0.02 [-1.79] | -0.03 [-2.93] | -0.13 [-3.28] | -0.05 [-1.85] |
| NV Table 4A (4): vol ratio, adj. R2 | -0.12 [-4.73], 60.3% | -0.13 [-6.73], 71.0% | -0.06 [-1.52], 3.3% | -0.16 [-4.75], 39.5% |
| NV Table 4A (5): TED vol with vol ratio | 0.02 [1.40] | -0.01 [-1.71] | -0.13 [-3.46] | -0.03 [-1.42] |
| NV Table 4B (1): TED vol on realized spread | -0.05 [-1.67] | -0.01 [-0.17] | -0.09 [-2.19] | -0.04 [-2.62] |
| NV Table 4B (4): FP-beta spread on realized spread, adj. R2 | -0.05 [-1.58] | 0.02 [0.56], -0.2% | 0.23 [9.07], 53.8% | 0.17 [4.70], 30.3% |

**Stocks after 2012.** NV's point holds again. The volatility ratio explains 71% of
the FP-beta spread, and the TED spread adds nothing once it is in. FP-betas still
compress a little when TED volatility is high (-0.03 to -0.06), but it is not
significant, and BAB's market beta doesn't rise in those months. The FP-beta spread
again tells us nothing about next month's realized spread. BAB still does worse when
TED goes up (Table 9), with the same sign as FP but only significant once the
controls in column 2 are added.

**Treasuries look different.**

- The betas of the bond buckets really do compress when TED volatility is high: the
  dispersion falls in both samples (t of -2.1 to -3.2 across the three measures), and
  the realized beta spread of the legs falls as well (Table 4B (1)).
- Unlike for stocks, this is not the FP-beta bias. The volatility ratio explains little
  of the bond FP-beta spread before 2019 (3.3%), and TED volatility stays significant
  with it in the regression. Bond FP-betas are also good forecasts of the legs' realized
  betas (R2 54%), because Treasuries trade every day and their correlations are stable.
- But the rest of FP's story doesn't show up in Treasury BAB returns. Its bond beta
  doesn't rise in high TED volatility months (-0.13, wrong sign), and BAB doesn't lose
  money when TED rises. After 2012 it actually earns more when TED rises (positive and
  significant), the opposite of FP's prediction.
- A likely reason: when TED volatility is high (1987, 1998, 2001, 2008), the Fed is
  usually cutting rates fast, so short-term yields move a lot. That raises the
  volatility of short bonds relative to long ones, which compresses the betas across
  maturities. It is a yield curve effect, not necessarily a sign that investors are
  funding constrained.

### Replacing TED with a SOFR spread (2018-2025)

TED needs LIBOR, so it ends in 2022. SOFR is the rate that replaced LIBOR, so we tried a
SOFR spread in its place and reran all five tables for stocks and Treasuries
(`sofr_*`, `sofr_bonds_*`). The catch is that SOFR is a different kind of rate. LIBOR
was what banks paid to borrow from each other unsecured for 3 months, so it carried
bank credit risk. SOFR is an overnight loan backed by Treasuries, so it has almost
none. That was the whole point of the switch, but bank credit risk is exactly what TED
was measuring.

We tried three versions (`sofr_vs_ted`, April 2018 - January 2022 where both exist):

| | std (%) | corr with TED level | corr with TED vol |
|---|---|---|---|
| SOFR minus the Fed's rate on reserves (used) | 0.10 | 0.16 | 0.08 |
| SOFR minus 3-month T-bill | 0.23 | 0.01 | 0.10 |
| SOFR minus 4-week T-bill | 0.18 | 0.14 | 0.12 |

None of them moves with TED. We use SOFR minus the reserve rate because both are
overnight rates. SOFR minus the 3-month T-bill is the closest copy of TED, but it mixes
an overnight rate with a 3-month one, so it mostly tracks expected rate changes (about
-1% during the 2022 hikes). The 4-week version jumps around in the 2023 debt ceiling
standoff. The reserve rate version does pick up the real repo market scares (September
2019, March 2020).

| Apr 2018 - Dec 2025 | Stocks | Treasuries |
|---|---|---|
| FP Table 9 (1): lagged SOFR spread | 0.001 [0.04] | 0.014 [2.17] |
| FP Table 9 (1): change in SOFR spread | -0.012 [-0.59] | 0.007 [1.05] |
| FP Table 10A: std of betas, high minus low vol | -0.01 [-0.31] | -0.13 [-1.25] |
| FP Table 10D: BAB beta, high minus low vol | -0.25 [-2.08] | -0.20 [-1.10] |
| NV Table 4A (1): SOFR vol on FP-beta spread | -0.02 [-2.29] | -0.01 [-0.51] |
| NV Table 4A (4): vol ratio, adj. R2 | -0.14 [-4.78], 75.1% | -0.15 [-1.99], 29.8% |
| NV Table 4A (5): SOFR vol with vol ratio | -0.01 [-0.51] | 0.01 [0.75] |
| NV Table 4B (1): SOFR vol on realized spread | 0.02 [0.60] | -0.03 [-1.28] |

Nothing here supports FP. BAB doesn't lose money when the SOFR spread rises, betas don't
compress, and BAB's stock market beta actually falls in high volatility months (the
opposite of FP's prediction). NV's result holds again for stocks: the volatility ratio
explains 75% of the FP-beta spread and the SOFR spread adds nothing. Given how little
the SOFR spread looks like TED and that there are only 92 months, we read this as "the
SOFR spread is not a good funding stress measure", not as evidence against FP. A spread
built from unsecured borrowing (e.g. 3-month financial commercial paper minus the
T-bill, from 1997) would be closer to TED if the group wants another try.

## 8. Things for the group to check

- The report should state FP's assumptions and our choices that differ from the papers
  (section 4 "Differences from NV", the standard errors, the 1931 start).
- FP Table 3 returns are about 0.1% higher in our version for every decile. Is the
  start date explanation good enough, or should we try starting earlier?
- Which NV numbers to put in the report tables: the published 2022 ones above, not the 2018 draft.
- The report should say clearly which FP and NV results we did not replicate (lists above)
  and why (data access, scope).
- Treasuries: are we happy with par bonds off the Fed curve as a stand-in for CRSP's
  bucket portfolios, the no-shrinkage choice, and 15 years for the last bucket?
- FP Table 10A (beta compression) does not replicate in our data, and it doesn't in NV's
  Table F1 either (section 3). Worth a paragraph in the report, since it supports NV's
  argument.
- Section 7: in bonds the betas do compress, but Treasury BAB returns don't act the way
  FP predict. Is the yield curve explanation convincing, and do we want it in the report
  or the talk?
- The SOFR spread tests (end of section 7): keep as a short "we tried this" paragraph, or
  drop? The SOFR spread barely moves with TED, so the results don't say much either way.
