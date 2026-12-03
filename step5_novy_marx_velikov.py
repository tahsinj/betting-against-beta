# Step 5: the Novy-Marx and Velikov (2022) critique.
#
# Everything uses NV's published sample, January 1968 to December 2019, so our numbers can
# be compared with theirs.
#
#   Test 1  rank weights vs equal / value weighted tercile sorts
#   Test 1b hedging with leverage (BAB) vs hedging directly with the market
#   Test 2  how many BAB dollars sit in nano caps and in each NYSE size decile
#   Test 3  FP betas: OLS betas instead (our version and NV's), forecast accuracy,
#           beta spreads from sorting on different estimators (NV Fig. 5), bias in
#           the market's FP-beta (and the vol elasticity behind it), and BAB's beta
#           at longer horizons
#   Test 4  returns net of transaction costs (Abdi-Ranaldo spreads, Gibbs as a check)
#   Test 5  is BAB spanned by profitability (RMW) and investment (CMA)?
#   Also    our plain OLS t-stats next to Newey-West ones and NV's published ones

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from helpers import (BLUE, DATA_DIR, FP_START, GREY, MODELS, NV_END, NV_START, NW_LAGS, ORANGE,
                     POST_END, POST_START, alpha, load_bab, load_factors, plot_style, regress,
                     regression_table, save_fig, save_table, strategy_table, subsample)

factors = load_factors()
names = {"bab": "BAB (FP rank weights)", "bab_equal": "equal weighted terciles",
         "bab_value": "value weighted terciles", "bab_rank_cap": "rank x market cap weights",
         "bab_ex_nano": "BAB without bottom NYSE decile",
         "bab_ols": "BAB with 1y daily OLS betas (ours)",
         "bab_ols_5y3d": "BAB with 5y 3-day OLS betas (NV)"}
series = {v: subsample(load_bab(v), NV_START, NV_END) for v in names}

# --- Test 1: does the weighting scheme drive BAB? ----------------------------------

weighting = ["bab", "bab_equal", "bab_value", "bab_rank_cap"]
test1 = strategy_table({names[v]: series[v]["bab"] for v in weighting}, factors,
                       models=("CAPM", "FF3", "FF5", "FF6"))
test1["corr with BAB"] = [series[v]["bab"].corr(series["bab"]["bab"]) for v in weighting]
save_table(test1.round(2), "nv_test1_weighting")

# --- Test 1b: hedging with leverage vs hedging directly (NV Section 2.2) -------------

# NV split BAB into r_L - r_H plus a long position in BAB's own rank weighted stocks
# that cancels the short market tilt of r_L - r_H. Their "directly hedged BAB" keeps
# r_L - r_H but hedges it by buying the market with borrowed money instead, in
# proportion to the strategy's market beta over the past year of daily returns. That
# beta is a Dimson beta: today's market return plus two lags (NV footnote 12 and
# Table C.9). They do it once with the equal weighted and once with the value
# weighted market.
legs = pd.read_parquet(os.path.join(DATA_DIR, "bab_legs_daily.parquet")).set_index("date")
ff_daily = pd.read_parquet(os.path.join(DATA_DIR, "ff_daily.parquet")).set_index("date").sort_index()
daily = pd.DataFrame({"low minus high": legs["low"] - legs["high"],
                      "EW": legs["ew_market"] - ff_daily["rf"], "VW": ff_daily["mktrf"]}).dropna()
for mkt in ["EW", "VW"]:
    daily[mkt + " lag 1"] = daily[mkt].shift(1)
    daily[mkt + " lag 2"] = daily[mkt].shift(2)
daily["month"] = daily.index.to_period("M")

# monthly market excess returns to hedge with
crsp_m = pd.read_parquet(os.path.join(DATA_DIR, "crsp_monthly.parquet"), columns=["permno", "date", "ret"])
crsp_m["month"] = crsp_m["date"].dt.to_period("M")
ew_market = crsp_m.drop_duplicates(["permno", "month"]).groupby("month")["ret"].mean()
markets = {"EW": ew_market - factors["rf"], "VW": factors["mktrf"]}

bab_all = load_bab("bab")
rows = []
for month in subsample(bab_all, NV_START, POST_END).index:
    past = daily[(daily["month"] >= month - 12) & (daily["month"] < month)].dropna()
    row = {"month": month, "low minus high": bab_all.loc[month, "r_L"] - bab_all.loc[month, "r_H"]}
    for mkt in ["EW", "VW"]:
        cols = [mkt, mkt + " lag 1", mkt + " lag 2"]
        hedge = -regress(past["low minus high"], past[cols]).params[cols].sum()
        row["hedge " + mkt] = hedge   # dollars of the market bought per $1 long and short
        row["directly hedged BAB, " + mkt] = row["low minus high"] + hedge * markets[mkt][month]
    rows.append(row)
hedged = pd.DataFrame(rows).set_index("month")
hedged.index = pd.PeriodIndex(hedged.index, freq="M")
# step 6 uses the months after 2012
hedged.set_index(hedged.index.to_timestamp()).to_parquet(os.path.join(DATA_DIR, "directly_hedged_bab.parquet"))

dh = subsample(hedged, NV_START, NV_END)
bab_nv = series["bab"]["bab"]
hedge_versions = {"BAB": bab_nv,
                  "directly hedged BAB, EW market": dh["directly hedged BAB, EW"],
                  "directly hedged BAB, VW market": dh["directly hedged BAB, VW"]}
test1b = strategy_table(hedge_versions, factors, models=("FF5", "FF6"))
test1b["vol (%/yr)"] = [r.std() * np.sqrt(12) * 100 for r in hedge_versions.values()]
test1b["corr with BAB"] = [r.corr(bab_nv) for r in hedge_versions.values()]
test1b["avg hedge ($ of market)"] = [np.nan, dh["hedge EW"].mean(), dh["hedge VW"].mean()]
save_table(test1b.round(2), "nv_test1b_directly_hedged")

# does each version explain the other? (NV Table C.9, columns 4, 8, 9 and 10)
rows = {}
for mkt in ["EW", "VW"]:
    r = dh["directly hedged BAB, " + mkt]
    on_bab = regress(r, bab_nv.to_frame("BAB"))
    bab_on = regress(bab_nv, r.to_frame("hedged"))
    rows[f"{mkt} market"] = {
        "alpha on BAB": on_bab.params["const"] * 100, "t(alpha on BAB)": on_bab.tvalues["const"],
        "loading on BAB": on_bab.params["BAB"],
        "BAB's alpha on it": bab_on.params["const"] * 100, "t(BAB's alpha)": bab_on.tvalues["const"],
        "BAB's loading on it": bab_on.params["hedged"], "R2 (%)": on_bab.rsquared * 100,
    }
save_table(pd.DataFrame(rows).T.round(2), "nv_test1b_spanning")

# --- Test 2: exposure to small stocks ------------------------------------------------

rows = {}
for v in ["bab", "bab_value", "bab_rank_cap", "bab_ex_nano"]:
    s = series[v]
    rows[names[v]] = {
        "long $": (1 / s["beta_L"]).mean(),    # each leg's weights sum to one
        "short $": (1 / s["beta_H"]).mean(),
        "$ in nano caps": s["nano_dollars"].mean(),
        "  of which long": s["nano_long"].mean(),
        "$ in bottom NYSE decile": s["bottom_decile_dollars"].mean(),
        "$ in micro caps (< NYSE p20)": s["micro_dollars"].mean(),
        "% of gross in micro caps": (s["micro_dollars"] / s["gross"]).mean() * 100,
    }
save_table(pd.DataFrame(rows).T.round(2), "nv_test2_small_stock_exposure")

# BAB holdings by NYSE size decile, cents per $1 of BAB (NV Table 1)
holdings = pd.read_parquet(os.path.join(DATA_DIR, "bab_holdings.parquet"))
holdings.index = pd.PeriodIndex(holdings["month"], freq="M")
holdings = subsample(holdings, NV_START, NV_END)
n_months = holdings.index.nunique()
by_decile = holdings.groupby("size_decile")[["long", "short"]].sum() / n_months * 100
by_decile.loc["total"] = by_decile.sum()
save_table(by_decile.round(1), "nv_test2b_holdings_by_size_decile")

# --- Test 3: FP betas ------------------------------------------------------------------

# (a) realized betas of the two legs vs their ex-ante betas. If the estimator is
# unbiased, realized and ex-ante should match and BAB should have zero market beta.
rows = {}
for v in ["bab", "bab_ols", "bab_ols_5y3d"]:
    s = series[v]
    rf = factors["rf"].reindex(s.index)
    fit = regress(s["bab"], factors["mktrf"])
    rows[names[v]] = {
        "beta_L ex ante": s["beta_L"].mean(),
        "beta_L realized": regress(s["r_L"] - rf, factors["mktrf"]).params["mktrf"],
        "beta_H ex ante": s["beta_H"].mean(),
        "beta_H realized": regress(s["r_H"] - rf, factors["mktrf"]).params["mktrf"],
        "BAB realized beta": fit.params["mktrf"], "t": fit.tvalues["mktrf"],
    }
save_table(pd.DataFrame(rows).T.round(2), "nv_test3a_leg_betas")

# BAB built from OLS betas. Our version uses 1-year daily OLS betas, which are
# biased down for thinly traded stocks, so it is the harsher test. NV's version
# (Appendix D, Fig. D.12) uses 5-year OLS betas on 3-day returns. NV report a
# 94.7% correlation with BAB and Sharpe ratios of 1.07 (BAB) vs 1.05.
ols_versions = ["bab", "bab_ols", "bab_ols_5y3d"]
test3b = strategy_table({names[v]: series[v]["bab"] for v in ols_versions}, factors)
test3b["corr with BAB"] = [series[v]["bab"].corr(series["bab"]["bab"]) for v in ols_versions]
save_table(test3b.round(3), "nv_test3b_ols_beta_bab")

# NV: neither BAB nor the 5-year OLS version has a significant alpha relative to
# the other, alone or together with the FF5 factors plus UMD
both = pd.DataFrame({"BAB": series["bab"]["bab"], "NV OLS BAB": series["bab_ols_5y3d"]["bab"]})
rows = {}
for y, x in [("BAB", "NV OLS BAB"), ("NV OLS BAB", "BAB")]:
    alone = regress(both[y], both[[x]])
    with_ff6 = regress(both[y], pd.concat([both[[x]], factors[MODELS["FF6"]]], axis=1))
    rows[f"{y} on {x}"] = {"alpha": alone.params["const"] * 100, "t": alone.tvalues["const"],
                           "alpha (+FF6)": with_ff6.params["const"] * 100, "t (+FF6)": with_ff6.tvalues["const"]}
save_table(pd.DataFrame(rows).T.round(2), "nv_test3b2_bab_vs_ols_bab")

# (b) stock-level forecasts: how well does each beta predict the beta realized
# over the next 12 months? We use two yardsticks: the daily OLS beta (which is
# biased down for illiquid stocks, so it favours the daily OLS forecast) and an
# OLS beta on 3-day returns (which mostly removes that bias).
betas = pd.read_parquet(os.path.join(DATA_DIR, "betas.parquet"))
betas["month"] = pd.PeriodIndex(betas["month"], freq="M")
future = betas[["permno", "month", "beta_ols_raw", "beta_3day"]].copy()
future["month"] = future["month"] - 12
future = future.rename(columns={"beta_ols_raw": "realized_daily", "beta_3day": "realized_3day"})
fc = betas.merge(future, on=["permno", "month"])
fc = fc[(fc["month"] >= pd.Period(NV_START, "M")) & (fc["month"] <= pd.Period(NV_END, "M"))]
fc = fc.dropna(subset=["beta_fp", "beta_ts", "beta_ols", "beta_ols_raw", "realized_daily", "realized_3day"])

rows = {}
for col, label in {"beta_ts": "FP, not shrunk", "beta_fp": "FP, shrunk",
                   "beta_ols_raw": "OLS 1y daily, not shrunk", "beta_ols": "OLS 1y daily, shrunk"}.items():
    out = {"mean": fc[col].mean()}
    for realized in ["realized_3day", "realized_daily"]:
        err = fc[col] - fc[realized]
        # average cross-sectional slope of realized on predicted (1 = spread not too wide or narrow)
        slopes = fc.groupby("month").apply(lambda g: np.polyfit(g[col], g[realized], 1)[0])
        tag = "3-day" if realized == "realized_3day" else "daily"
        out[f"bias ({tag})"] = err.mean()
        out[f"RMSE ({tag})"] = np.sqrt((err ** 2).mean())
        out[f"slope ({tag})"] = slopes.mean()
    rows[label] = out
save_table(pd.DataFrame(rows).T.round(3), "nv_test3c_beta_forecasts")

# NV Fig. 5: sort stocks on each beta estimator into 2, 3, 5 and 10 portfolios
# (name breaks, rebalanced monthly) and measure the realized beta spread between
# the top and bottom portfolio with a full sample CAPM regression on monthly returns.
# NV don't say how the portfolios are weighted, so we show both. We use the stocks
# that have all four estimates so every estimator is sorted on the same stocks.
estimators = {"beta_dimson": "Dimson", "beta_3day": "OLS (3-day)",
              "beta_fp": "Frazzini-Pedersen", "beta_ols_raw": "OLS (1-day)"}
monthly = pd.read_parquet(os.path.join(DATA_DIR, "crsp_monthly.parquet"), columns=["permno", "date", "cap", "ret"])
monthly["month"] = monthly["date"].dt.to_period("M")
monthly = monthly.drop_duplicates(["permno", "month"])
nxt = monthly[["permno", "month", "ret"]].copy()
nxt["month"] = nxt["month"] - 1
sorts = betas[["permno", "month"] + list(estimators)].merge(monthly[["permno", "month", "cap"]], on=["permno", "month"])
sorts = sorts.merge(nxt.rename(columns={"ret": "ret_next"}), on=["permno", "month"]).dropna()
sorts = sorts[(sorts["month"] >= pd.Period(NV_START, "M") - 1) & (sorts["month"] <= pd.Period(NV_END, "M") - 1)]
sorts["w_ret"] = sorts["cap"] * sorts["ret_next"]

rows = {}
for col, label in estimators.items():
    pct = sorts.groupby("month")[col].rank(pct=True)
    for n in [2, 3, 5, 10]:
        port = np.ceil(pct * n).astype(int)
        g = sorts.groupby(["month", port])
        ew = g["ret_next"].mean().unstack()
        vw = (g["w_ret"].sum() / g["cap"].sum()).unstack()
        for weighting, rets in [("EW", ew), ("VW", vw)]:
            rets.index = rets.index + 1   # returns are earned the month after the sort
            excess = rets.sub(factors["rf"].reindex(rets.index), axis=0)
            b_high = regress(excess[n], factors["mktrf"]).params["mktrf"]
            b_low = regress(excess[1], factors["mktrf"]).params["mktrf"]
            rows[(label, weighting, n)] = b_high - b_low
test3f = pd.Series(rows).unstack()
test3f.columns = [f"{n} portfolios" for n in test3f.columns]
save_table(test3f.round(2), "nv_test3f_beta_sort_spreads")

# (c) the market's FP-beta. The market's true beta is always 1, so the value
# weighted average FP-beta across all stocks shows the bias in the estimator.
# NV find a mean of 1.05 that moves with the 1-year / 5-year market volatility ratio.
crsp = pd.read_parquet(os.path.join(DATA_DIR, "crsp_monthly.parquet"), columns=["permno", "date", "cap"])
crsp["month"] = crsp["date"].dt.to_period("M")
mk = betas.merge(crsp[["permno", "month", "cap"]], on=["permno", "month"]).dropna(subset=["beta_fp", "cap"])
mk["w"] = mk["cap"] / mk.groupby("month")["cap"].transform("sum")
market_fp_beta = (mk["w"] * mk["beta_fp"]).groupby(mk["month"]).sum().rename("market FP-beta")

ff = pd.read_parquet(os.path.join(DATA_DIR, "ff_daily.parquet")).set_index("date").sort_index()
mkt = np.log1p(ff["mktrf"] + ff["rf"]) - np.log1p(ff["rf"])
vol_ratio = np.log(mkt.rolling(252).std() / mkt.rolling(1260).std())
vol_ratio = vol_ratio.groupby(vol_ratio.index.to_period("M")).last().rename("log vol ratio")

mb = subsample(pd.concat([market_fp_beta, vol_ratio], axis=1).dropna(), NV_START, NV_END)
fit = regress(mb["market FP-beta"], mb["log vol ratio"], lags=60)
test3d = pd.Series({"mean market FP-beta": mb["market FP-beta"].mean(),
                    "std": mb["market FP-beta"].std(),
                    "slope on log(vol 1y / vol 5y)": fit.params["log vol ratio"],
                    "t (NW, 60 lags)": fit.tvalues["log vol ratio"],
                    "R2": fit.rsquared})
save_table(test3d.round(3).to_frame("value"), "nv_test3d_market_fp_beta")

# (e) why the FP-beta moves with the vol ratio (our addition, related to NV Section
# 4.3 and Fig. 7). The FP-beta uses 1-year volatilities but a 5-year correlation. If
# each stock's 1y/5y vol ratio moved one for one with the market's, the two would
# cancel. We estimate how much it actually moves (the elasticity gamma):
#   change in log(vol_1y_i / vol_5y_i) = a_i + gamma * change in log(vol_1y_m / vol_5y_m)
# Vols are std of daily log excess returns over the past 12 and 60 months (at least
# 120 and 750 days, FP's minimums), worked out from monthly sums of x and x^2 so we
# don't need a rolling window over every stock's daily returns.
def window_vol(sums, months, min_days):
    s = sums.rolling(months, min_periods=1).sum()
    var = (s["x2"] - s["x"] ** 2 / s["n"]) / (s["n"] - 1)
    return np.sqrt(var).where(s["n"] >= min_days)


def monthly_sums(x, months):
    df = pd.DataFrame({"x": x, "x2": x ** 2, "n": 1.0})
    return df.groupby(months).sum()


log_rf = np.log1p(ff["rf"])
mkt_sums = monthly_sums(mkt, mkt.index.to_period("M"))
mkt_change = np.log(window_vol(mkt_sums, 12, 120) / window_vol(mkt_sums, 60, 750)).diff()

parts = []
for f in sorted(glob.glob(os.path.join(DATA_DIR, "crsp_daily", "*.parquet"))):
    d = pd.read_parquet(f, columns=["permno", "date", "ret"]).dropna()
    d = d[d["ret"] > -1]
    x = np.log1p(d["ret"]).values - log_rf.reindex(d["date"]).values
    parts.append(monthly_sums(x, [d["permno"].values, d["date"].dt.to_period("M").values]))
stock_sums = pd.concat(parts)   # one row per stock-month (each file is one year)


def ratio_change(s):
    s = s.droplevel(0)
    # fill months with no trades with zeros so the windows are calendar months
    s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"), fill_value=0)
    return np.log(window_vol(s, 12, 120) / window_vol(s, 60, 750)).diff()


panel = stock_sums.groupby(level=0).apply(ratio_change).rename("stock").reset_index()
panel.columns = ["permno", "month", "stock"]
panel["market"] = mkt_change.reindex(panel["month"]).values
panel = panel.replace([np.inf, -np.inf], np.nan).dropna()
# a few stocks with almost no price changes give huge jumps in the ratio, so we
# also show the result with the stock side winsorized at 1% / 99% each month
by_month = panel.groupby("month")["stock"]
panel["stock (winsorized)"] = panel["stock"].clip(by_month.transform(lambda s: s.quantile(0.01)),
                                                  by_month.transform(lambda s: s.quantile(0.99)))


def elasticity(start, end, col):
    """Panel regression with stock fixed effects (demeaning within each stock).
    Every stock has the same right hand side each month and the windows overlap, so
    we use Driscoll-Kraay standard errors (12 lags), which allow for both."""
    p = subsample(panel.set_index("month"), start, end).sort_index()
    y = p[col] - p.groupby("permno")[col].transform("mean")
    x = p["market"] - p.groupby("permno")["market"].transform("mean")
    months = p.index.astype(int).values
    res = sm.OLS(y.values, x.values).fit(cov_type="hac-groupsum",
                                         cov_kwds={"time": months - months.min(), "maxlags": 12})
    return {"gamma": res.params[0], "t (Driscoll-Kraay)": res.tvalues[0], "within R2": res.rsquared,
            "stock-months": len(p), "stocks": p["permno"].nunique()}


rows = {}
for label, (start, end) in {"1968-2019 (NV)": (NV_START, NV_END), "1931-2012 (FP)": (FP_START, "2012-03"),
                            "2012-2025": (POST_START, POST_END)}.items():
    rows[label] = elasticity(start, end, "stock")
    rows[label + ", winsorized"] = elasticity(start, end, "stock (winsorized)")
save_table(pd.DataFrame(rows).T.round(3), "nv_test3g_vol_elasticity")

# (d) BAB's beta at longer horizons (NV Table 4): small stocks react to the
# market with a delay, so lagged market returns pick up extra exposure. The
# interaction term checks whether BAB's beta moves with market volatility.
lags = pd.DataFrame({"mkt": factors["mktrf"], "mkt lag 1": factors["mktrf"].shift(1),
                     "mkt lag 2": factors["mktrf"].shift(2)})
z = (vol_ratio - vol_ratio.mean()) / vol_ratio.std()
lags["mkt x vol ratio"] = factors["mktrf"] * z.shift(1).reindex(factors.index)
bab = series["bab"]["bab"]
cols = {}
for label, X in {"(1)": ["mkt"], "(2)": ["mkt", "mkt lag 1", "mkt lag 2"],
                 "(3)": ["mkt", "mkt lag 1", "mkt lag 2", "mkt x vol ratio"]}.items():
    res = regress(bab, lags[X])
    coefs = res.params.copy()
    coefs["const"] *= 100   # intercept in % per month
    cols[label] = {k: f"{coefs[k]:.2f} ({res.tvalues[k]:.2f})" for k in coefs.index}
test3e = pd.DataFrame(cols).rename(index={"const": "intercept (%)"}).fillna("")
save_table(test3e, "nv_test3e_bab_lagged_beta")

# --- Test 4: transaction costs -----------------------------------------------------

rows = {}
for v in ["bab", "bab_ex_nano", "bab_rank_cap", "bab_value"]:
    s = series[v]
    gross = s["bab"]
    net = s["bab"] - s["cost"]   # cost of rebalancing at the start of the month
    ff5_net, ff5_t = alpha(net, factors, "FF5")
    ff6_net, ff6_t = alpha(net, factors, "FF6")
    rows[names[v]] = {
        "gross mean": gross.mean() * 100,
        # NV define turnover as the average of purchases and sales, per year
        "turnover (%/yr)": s["turnover"].mean() / 2 * 12 * 100,
        "cost": s["cost"].mean() * 100,
        "net mean": net.mean() * 100,
        "t(net)": net.mean() / net.std() * np.sqrt(len(net)),
        "% of gross lost": s["cost"].mean() / gross.mean() * 100,
        "net FF5 alpha": ff5_net * 100, "t(FF5)": ff5_t,
        "net FF6 alpha": ff6_net * 100, "t(FF6)": ff6_t,
    }
save_table(pd.DataFrame(rows).T.round(2), "nv_test4_transaction_costs")

# robustness: the same costs using Hasbrouck's Gibbs estimates (what NV's cost
# method is built on). These only go up to 2009, so compare on 1968-2009.
rows = {}
for v in ["bab", "bab_ex_nano", "bab_rank_cap", "bab_value"]:
    s = subsample(series[v], NV_START, "2009-12")
    row = {"gross mean": s["bab"].mean() * 100}
    for col, label in [("cost", "Abdi-Ranaldo"), ("cost_gibbs", "Gibbs")]:
        net = s["bab"] - s[col]
        ff5_net, ff5_t = alpha(net, factors, "FF5")
        row[f"cost ({label})"] = s[col].mean() * 100
        row[f"net mean ({label})"] = net.mean() * 100
        row[f"net FF5 alpha ({label})"] = ff5_net * 100
        row[f"t ({label})"] = ff5_t
    rows[names[v]] = row
save_table(pd.DataFrame(rows).T.round(2), "nv_test4b_costs_gibbs_1968_2009")

# --- Test 5: spanning by profitability and investment ------------------------------

save_table(regression_table(series["bab"]["bab"], factors, ["CAPM", "FF3", "FF5", "FF6"]), "nv_test5_bab_ff6")
save_table(regression_table(series["bab_value"]["bab"], factors, ["CAPM", "FF3", "FF5", "FF6"]), "nv_test5b_value_bab_ff6")
save_table(regression_table(series["bab"]["bab"] - series["bab"]["cost"], factors, ["CAPM", "FF3", "FF5", "FF6"]),
           "nv_test5c_net_bab_ff6")
save_table(regression_table(series["bab_value"]["bab"] - series["bab_value"]["cost"], factors,
                            ["CAPM", "FF3", "FF5", "FF6"]), "nv_test5d_net_value_bab_ff6")

# --- t-stats: Newey-West vs plain OLS -------------------------------------------------

# NV don't say which standard errors they use for these tables. Their published
# numbers (Tables C.7 and C.8) are typed in below so we can see which of ours they
# are closer to. "mean" is the average return (a regression on a constant only).
nv_published = {
    ("bab", "mean"): (1.05, 7.69), ("bab", "FF3"): (0.94, 7.05),
    ("bab", "FF5"): (0.65, 5.11), ("bab", "FF6"): (0.51, 4.13),
    ("bab_equal", "mean"): (1.02, 7.53), ("bab_equal", "FF5"): (0.62, 4.94),
    ("bab_equal", "FF6"): (0.49, 3.95),
    ("bab_value", "mean"): (0.54, 3.47), ("bab_value", "FF5"): (0.24, 1.68),
    ("bab_value", "FF6"): (0.14, 0.96),
}
rows = {}
for (v, model), (nv_alpha, nv_t) in nv_published.items():
    y = series[v]["bab"]
    X = pd.DataFrame(index=y.index) if model == "mean" else factors[MODELS[model]]
    nw, ols = regress(y, X, lags=NW_LAGS), regress(y, X)
    rows[(names[v], model)] = {"ours": nw.params["const"] * 100, "NV": nv_alpha,
                               "t Newey-West": nw.tvalues["const"], "t plain OLS": ols.tvalues["const"],
                               "t NV": nv_t}
save_table(pd.DataFrame(rows).T.round(2), "nv_tstats_nw_vs_ols")

# --- Figures ---------------------------------------------------------------------------

plot_style()

# nano-cap dollars over the whole sample (12-month moving average)
full = subsample(load_bab("bab"), FP_START)
fig, ax = plt.subplots()
ax.plot(full.index.to_timestamp(), full["nano_dollars"].rolling(12).mean(), color=BLUE, label="nano caps (bottom 1% of market cap)")
ax.plot(full.index.to_timestamp(), full["micro_dollars"].rolling(12).mean(), color=ORANGE, label="micro caps (< NYSE 20th pct)")
ax.axvline(pd.Timestamp(POST_START), color=GREY, linestyle=":", linewidth=1)
ax.set_ylabel("dollars per $1 of BAB (12m avg)")
ax.set_title("BAB dollars held in the smallest stocks", loc="left")
ax.legend()
save_fig(fig, "fig3_nano_caps")

# BAB vs the directly hedged versions, all scaled to BAB's volatility (NV Fig. 3)
fig, ax = plt.subplots()
styles = {"BAB": (GREY, ":"), "directly hedged BAB, EW market": (BLUE, "-"),
          "directly hedged BAB, VW market": (ORANGE, "-.")}
for name, r in hedge_versions.items():
    scaled = r * bab_nv.std() / r.std()
    color, style = styles[name]
    ax.plot(scaled.index.to_timestamp(), (1 + scaled).cumprod(), color=color, linestyle=style, label=name)
ax.set_yscale("log")
ax.set_ylabel("value of $1 (log scale)")
ax.set_title(f"BAB vs directly hedged BAB, {NV_START[:4]}-{NV_END[:4]}", loc="left")
ax.legend()
save_fig(fig, "fig8_directly_hedged_bab")

# gross vs net cumulative returns
s = series["bab"]
fig, ax = plt.subplots()
ax.plot(s.index.to_timestamp(), (1 + s["bab"]).cumprod(), color=BLUE, label="BAB, gross")
ax.plot(s.index.to_timestamp(), (1 + s["bab"] - s["cost"]).cumprod(), color=ORANGE, label="BAB, net of trading costs")
v = series["bab_rank_cap"]
ax.plot(v.index.to_timestamp(), (1 + v["bab"] - v["cost"]).cumprod(), color=GREY, linestyle="--", label="rank x cap weighted, net")
ax.set_yscale("log")
ax.set_ylabel("value of $1 (log scale)")
ax.set_title(f"BAB before and after trading costs, {NV_START[:4]}-{NV_END[:4]}", loc="left")
ax.legend()
save_fig(fig, "fig4_net_of_costs")

# the market's FP-beta and the market volatility ratio (NV Figure 5)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
t = mb.index.to_timestamp()
ax1.plot(t, mb["market FP-beta"], color=BLUE)
ax1.axhline(1, color=GREY, linewidth=0.8)
ax1.set_ylabel("FP-beta of market")
ax1.set_title("The market's true beta is 1, its FP-beta is not", loc="left")
ax2.plot(t, mb["log vol ratio"], color=ORANGE)
ax2.axhline(0, color=GREY, linewidth=0.8)
ax2.set_ylabel("log(1y / 5y vol)")
save_fig(fig, "fig6_market_fp_beta")
