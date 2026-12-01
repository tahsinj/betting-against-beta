# Step 8: the TED spread tests. FP use the TED spread as a proxy for funding
# constraints (Section 5.2 and 6), NV argue the beta compression result only
# shows up because of the bias in FP-betas (Section 4.4, Table 4).
#
#   FP Table 9 (col 1-2)  BAB on the lagged TED level and the change in TED
#   FP Table 10 A         cross-sectional dispersion of FP-betas by TED volatility
#   FP Table 10 D         BAB's market beta by TED volatility
#   NV Table 4 A          predicting the FP-beta spread between BAB's two legs
#   NV Table 4 B          predicting the realized (one month of daily data) beta
#                         spread between the two legs
#   NV Table F1           predicting the dispersion of all stocks' FP-betas (stocks
#                         with TED only)
#
# Each test is run three ways:
#   1. US stocks on FP's / NV's own sample (the replication)
#   2. US stocks after 2012 (our extension)
#   3. Treasury BAB from step 7, on both samples (our extension: FP only use
#      Treasuries inside their pooled "all assets" regressions, NV only do stocks)
# and then once more for stocks and Treasuries with a SOFR spread in place of TED,
# April 2018 - December 2025 (our extension, see below).
#
# TED volatility in a month = std of the daily changes in the TED spread that month
# (FP's definition, NV use the same one). Our TED data start in January 1986, FP's
# in December 1984. The TED data end in January 2022, when the Fed stopped its LIBOR
# based series (LIBOR was being phased out). After 2012 the TED regressions therefore
# stop in early 2022, while the ones that only use the volatility ratio run to the
# end of 2025.
#
# SOFR spread = SOFR minus the rate the Fed pays on bank reserves (IOER, IORB from
# July 2021). SOFR is an overnight rate, so we compare it with another overnight
# rate. SOFR minus the 3-month T-bill (the closest copy of TED) mostly tracks
# expected rate changes, e.g. it is about -1% during the 2022 hikes. Neither is
# really like TED: SOFR loans are backed by Treasuries, so there is almost no bank
# credit risk in it. Table sofr_vs_ted shows how little the versions move with TED.

import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

from helpers import (DATA_DIR, FP_END, NV_END, POST_END, POST_START, load_bab, load_factors,
                     regress, save_table, subsample)

TED_START = "1986-01"
SOFR_START = "2018-04"   # first month of SOFR
# NV and FP use 60 lags on 25-35 years of data. After 2012 we only have 10-14 years,
# so we use 12 lags there.
LONG_LAGS, SHORT_LAGS = 60, 12
factors = load_factors()

# --- monthly spread level and volatility ------------------------------------------


def monthly(daily):
    """Level at the end of each month and std of the daily changes in the month."""
    months = daily.index.to_period("M")
    return daily.groupby(months).last(), daily.diff().groupby(months).std()


ted = pd.read_parquet(os.path.join(DATA_DIR, "ted_daily.parquet")).set_index("date")["ted"]
ted_level, ted_vol = monthly(ted)   # in percent

rates = pd.read_parquet(os.path.join(DATA_DIR, "sofr_daily.parquet")).set_index("date")
versions = {"SOFR minus reserve rate (used)": rates["sofr"] - rates["reserve_rate"],
            "SOFR minus 3-month T-bill": rates["sofr"] - rates["tbill_3m"],
            "SOFR minus 4-week T-bill": rates["sofr"] - rates["tbill_4wk"]}

# how much do the SOFR versions look like TED where both exist (Apr 2018 - Jan 2022)?
rows = {}
for name, daily in versions.items():
    level, vol = monthly(daily)
    rows[name] = {"mean": daily.mean(), "std": daily.std(), "min": daily.min(), "max": daily.max(),
                  "corr with TED level": level.corr(ted_level), "corr with TED vol": vol.corr(ted_vol)}
save_table(pd.DataFrame(rows).T.round(2), "sofr_vs_ted")

sofr_level, sofr_vol = monthly(versions["SOFR minus reserve rate (used)"])
TED = ("TED", ted_level, ted_vol)
SOFR = ("SOFR spread", sofr_level, sofr_vol)


def coef_table(y, X, specs, lags):
    """One column per spec: coefficient with t-stat in brackets, plus adjusted R2."""
    cols = {}
    for label, names in specs.items():
        res = regress(y, X[names], lags)
        col = {k: f"{res.params[k]:.3f} [{res.tvalues[k]:.2f}]" for k in res.params.index}
        col["adj. R2 (%)"] = f"{res.rsquared_adj * 100:.1f}"
        col["months"] = str(int(res.nobs))
        cols[label] = col
    stats = ["adj. R2 (%)", "months"]
    rows = list(dict.fromkeys(k for col in cols.values() for k in col if k not in stats)) + stats
    return pd.DataFrame(cols).reindex(rows).rename(index={"const": "intercept"}).fillna("")


def fp_table9(bab, market, spread, start, end):
    """FP Table 9 columns 1-2. FP use White standard errors here (Newey-West with 0
    lags is the same thing). Their column 2 also controls for lagged inflation and
    a short volatility strategy, which we don't have. spread is (name, level, vol)."""
    name, level, vol = spread
    X = pd.DataFrame({
        f"lagged {name}": level.shift(1),
        f"change in {name}": level - level.shift(1),
        "beta spread": (bab["beta_H"] - bab["beta_L"]) / (bab["beta_H"] * bab["beta_L"]),
        "lagged BAB": bab["bab"].shift(1),
        "market return": market,
    })
    y = subsample(bab["bab"], start, end)
    both = [f"lagged {name}", f"change in {name}"]
    return coef_table(y, X, {"(1)": both, "(2)": both + ["beta spread", "lagged BAB", "market return"]},
                      lags=0)


def vol_groups(vol, start, end):
    """Dummies for low / medium / high TED (or SOFR spread) volatility (P1 / P2 / P3)
    in the previous month, so they are known when the month starts. Breakpoints are
    the thirds of the sample, as in FP."""
    vol_prev = subsample(vol.shift(1), start, end).dropna()
    group = pd.qcut(vol_prev, 3, labels=["P1", "P2", "P3"])
    return pd.get_dummies(group).astype(float)


def fp_table10a(dispersion, dummies, lags):
    """Average dispersion of betas in each TED volatility group."""
    table = {}
    for col in dispersion.columns:
        data = pd.concat([dispersion[col], dummies], axis=1).dropna()
        res = sm.OLS(data[col], data[dummies.columns]).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        diff = res.t_test("P3 - P1 = 0")
        out = {"all": data[col].mean()}
        out.update(res.params.to_dict())
        out["P3 minus P1"] = float(diff.effect[0])
        out["t (P3 minus P1)"] = float(diff.tvalue[0, 0])
        table[col] = out
    return pd.DataFrame(table).round(2)


def fp_table10d(bab_ret, market, controls, dummies, lags):
    """BAB's market beta in each TED volatility group. controls maps a model name
    to the other factors in that model."""
    table = {}
    for model, other in controls.items():
        X = pd.concat([dummies.mul(market.reindex(dummies.index), axis=0), other], axis=1)
        data = pd.concat([bab_ret.rename("bab"), X], axis=1).dropna()
        res = sm.OLS(data["bab"], sm.add_constant(data.iloc[:, 1:])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        diff = res.t_test("P3 - P1 = 0")
        row = {"alpha (%)": f"{res.params['const'] * 100:.2f} [{res.tvalues['const']:.2f}]"}
        for d in dummies.columns:
            row[d] = f"{res.params[d]:.2f} [{res.tvalues[d]:.2f}]"
        row["P3 minus P1"] = f"{float(diff.effect[0]):.2f} [{float(diff.tvalue[0, 0]):.2f}]"
        row["months"] = str(int(res.nobs))
        table[model] = row
    return pd.DataFrame.from_dict(table, orient="index")


def dispersion_of(betas):
    """Cross-sectional std, mean absolute deviation and interquintile range of the
    betas each month. betas is a table with one row per month."""
    return pd.DataFrame({
        "standard deviation": betas.std(axis=1),
        "mean absolute deviation": betas.sub(betas.mean(axis=1), axis=0).abs().mean(axis=1),
        "interquintile range": betas.quantile(0.8, axis=1) - betas.quantile(0.2, axis=1),
    })


def dispersion_specs(name):
    """The six columns of NV Table 4 panel A (and Table F1)."""
    return {"(1)": [f"{name} vol"], "(2)": [name], "(3)": [f"{name} vol", name],
            "(4)": ["log vol ratio"], "(5)": [f"{name} vol", "log vol ratio"],
            "(6)": [name, "log vol ratio"]}


def nv_table4(bab, realized, vol_ratio, spread, start, end, lags):
    """NV Table 4. NV scale the predictors to mean 0 and std 1 over the sample, so
    a slope is the effect of a one standard deviation change."""
    name, level, vol = spread
    fp_spread = bab["beta_H"] - bab["beta_L"]
    X = pd.DataFrame({f"{name} vol": vol.shift(1), name: level.shift(1),
                      "log vol ratio": vol_ratio.shift(1), "FP-beta spread": fp_spread,
                      "lagged realized spread": realized.shift(1)})
    X = subsample(X, start, end)
    X = (X - X.mean()) / X.std()

    panel_a = coef_table(subsample(fp_spread, start, end), X, dispersion_specs(name), lags)
    panel_b = coef_table(subsample(realized, start, end), X,
                         {"(1)": [f"{name} vol"], "(2)": [name], "(3)": ["log vol ratio"],
                          "(4)": ["FP-beta spread"], "(5)": ["lagged realized spread"],
                          "(6)": [f"{name} vol", name, "log vol ratio", "FP-beta spread", "lagged realized spread"]},
                         lags)
    return panel_a, panel_b


def nv_table_f1(dispersion, vol_ratio, spread, start, end, lags):
    """NV Appendix F Table F1: the same regressions as Table 4 panel A, but on the
    dispersion of all stocks' FP-betas (FP's Table 10A measure) instead of the leg
    spread. Panel A uses the standard deviation, panel B the mean absolute deviation."""
    name, level, vol = spread
    X = pd.DataFrame({f"{name} vol": vol.shift(1), name: level.shift(1),
                      "log vol ratio": vol_ratio.shift(1)})
    X = subsample(X, start, end)
    X = (X - X.mean()) / X.std()
    panel_a = coef_table(subsample(dispersion["standard deviation"], start, end), X,
                         dispersion_specs(name), lags)
    panel_b = coef_table(subsample(dispersion["mean absolute deviation"], start, end), X,
                         dispersion_specs(name), lags)
    return panel_a, panel_b


# table name suffix -> (start and end for the FP tables, start and end for NV's, lags)
TED_SAMPLES = {"": (TED_START, FP_END, TED_START, NV_END, LONG_LAGS),
               "_post_2012": (POST_START, POST_END, POST_START, POST_END, SHORT_LAGS)}
SOFR_SAMPLES = {"": (SOFR_START, POST_END, SOFR_START, POST_END, SHORT_LAGS)}


def run_all(prefix, samples, spread, bab, market, dispersion, controls, realized, vol_ratio):
    """All five tables for each sample."""
    for suffix, (fp_start, fp_end, nv_start, nv_end, lags) in samples.items():
        save_table(fp_table9(bab, market, spread, fp_start, fp_end), f"{prefix}fp_table9{suffix}")
        dummies = vol_groups(spread[2], fp_start, fp_end)
        save_table(fp_table10a(dispersion, dummies, lags), f"{prefix}fp_table10a_dispersion{suffix}")
        save_table(fp_table10d(bab["bab"], market, controls, dummies, lags),
                   f"{prefix}fp_table10d_conditional_beta{suffix}")
        panel_a, panel_b = nv_table4(bab, realized, vol_ratio, spread, nv_start, nv_end, lags)
        save_table(panel_a, f"{prefix}nv_table4a_fp_beta_spread{suffix}")
        save_table(panel_b, f"{prefix}nv_table4b_realized_beta_spread{suffix}")


# --- US stocks ------------------------------------------------------------------------

bab = load_bab("bab")

# 1-year / 5-year market volatility ratio from daily returns, same as step 5
ff = pd.read_parquet(os.path.join(DATA_DIR, "ff_daily.parquet")).set_index("date").sort_index()
mkt_daily = np.log1p(ff["mktrf"] + ff["rf"]) - np.log1p(ff["rf"])
vol_ratio = np.log(mkt_daily.rolling(252).std() / mkt_daily.rolling(1260).std())
vol_ratio = vol_ratio.groupby(vol_ratio.index.to_period("M")).last()

# dispersion of the FP-betas of all stocks each month
betas = pd.read_parquet(os.path.join(DATA_DIR, "betas.parquet"), columns=["month", "beta_fp"]).dropna()
betas["month"] = pd.PeriodIndex(betas["month"], freq="M")
g = betas.groupby("month")["beta_fp"]
stock_dispersion = pd.DataFrame({
    "standard deviation": g.std(),
    "mean absolute deviation": g.apply(lambda b: (b - b.mean()).abs().mean()),
    "interquintile range": g.quantile(0.8) - g.quantile(0.2),
})

# realized one-month beta of each BAB leg: Dimson beta (today's plus yesterday's
# market) from the leg's daily returns over the month it is held (from step 3)
mkt = ff["mktrf"].rename("mkt")
leg_daily = pd.read_parquet(os.path.join(DATA_DIR, "bab_legs_daily.parquet")).set_index("date")
leg_daily = leg_daily.loc[leg_daily.index >= TED_START, ["low", "high"]]
leg_daily = leg_daily.sub(ff["rf"], axis=0).dropna()
leg_daily["mkt"] = mkt
leg_daily["mkt lag"] = mkt.shift(1)


def dimson_beta(df, col):
    res = sm.OLS(df[col], sm.add_constant(df[["mkt", "mkt lag"]])).fit()
    return res.params["mkt"] + res.params["mkt lag"]


realized = leg_daily.groupby(leg_daily.index.to_period("M")).apply(
    lambda df: dimson_beta(df, "high") - dimson_beta(df, "low"))

stock_controls = {"CAPM": factors[[]], "three factors": factors[["smb", "hml"]],
                  "four factors": factors[["smb", "hml", "umd"]]}
for prefix, samples, spread in [("ted_", TED_SAMPLES, TED), ("sofr_", SOFR_SAMPLES, SOFR)]:
    run_all(prefix, samples, spread, bab, factors["mktrf"], stock_dispersion, stock_controls,
            realized, vol_ratio)

# NV Table F1 (stocks, TED). Checks FP's Table 10A result with regressions instead of
# the three TED volatility groups.
for suffix, (_, _, nv_start, nv_end, lags) in TED_SAMPLES.items():
    panel_a, panel_b = nv_table_f1(stock_dispersion, vol_ratio, TED, nv_start, nv_end, lags)
    save_table(panel_a, f"ted_nv_tablef1a_beta_std{suffix}")
    save_table(panel_b, f"ted_nv_tablef1b_beta_mad{suffix}")

# --- Treasuries (step 7) ----------------------------------------------------------------


def load_treasury(name):
    df = pd.read_parquet(os.path.join(DATA_DIR, name + ".parquet"))
    df.index = df.index.to_period("M")
    return df


bond_bab = load_treasury("treasury_bab")
bond_market = load_treasury("treasury_monthly")["bond market"]
bond_betas = load_treasury("treasury_betas")

# bond FP-betas use 12 months of volatility and 60 months of correlation, so the
# matching volatility ratio is 12 month / 60 month volatility of the bond market
log_bond = np.log1p(bond_market)
bond_vol_ratio = np.log(log_bond.rolling(12).std() / log_bond.rolling(60).std())

# only seven bond buckets, so the dispersion is across seven betas each month.
# The market beta is against the bond market, with no other factors.
for prefix, samples, spread in [("ted_bonds_", TED_SAMPLES, TED), ("sofr_bonds_", SOFR_SAMPLES, SOFR)]:
    run_all(prefix, samples, spread, bond_bab, bond_market, dispersion_of(bond_betas),
            {"bond market only": bond_market.to_frame()[[]]}, bond_bab["realized spread"], bond_vol_ratio)
