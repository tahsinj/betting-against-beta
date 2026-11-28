# Step 8: the TED spread tests. FP use the TED spread as a proxy for funding
# constraints (Section 5.2 and 6), NV argue the beta compression result only
# shows up because of the bias in FP-betas (Section 4.4, Table 4).
#
#   FP Table 9 (col 1-2)  BAB on the lagged TED level and the change in TED
#   FP Table 10 A         cross-sectional dispersion of FP-betas by TED volatility
#   FP Table 10 D         BAB's market beta by TED volatility
#   NV Table 4 A          predicting the FP-beta spread between BAB's two legs
#   NV Table 4 B          predicting the realized (Dimson, one month of daily data)
#                         beta spread between the two legs
#
# TED volatility in a month = std of the daily changes in the TED spread that month
# (FP's definition, NV use the same one). Our TED data start in January 1986, FP's
# in December 1984.

import glob
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

from helpers import (DATA_DIR, FP_END, MODELS, NV_END, load_bab, load_factors, regress,
                     save_table, subsample)

TED_START = "1986-01"
factors = load_factors()
bab = load_bab("bab")

# --- monthly TED level and volatility ---------------------------------------------

ted = pd.read_parquet(os.path.join(DATA_DIR, "ted_daily.parquet")).set_index("date")["ted"]
by_month = ted.groupby(ted.index.to_period("M"))
ted_level = by_month.last()                         # in percent
ted_vol = ted.diff().groupby(ted.index.to_period("M")).std()

# 1-year / 5-year market volatility ratio, same as step 5
ff = pd.read_parquet(os.path.join(DATA_DIR, "ff_daily.parquet")).set_index("date").sort_index()
mkt_daily = np.log1p(ff["mktrf"] + ff["rf"]) - np.log1p(ff["rf"])
vol_ratio = np.log(mkt_daily.rolling(252).std() / mkt_daily.rolling(1260).std())
vol_ratio = vol_ratio.groupby(vol_ratio.index.to_period("M")).last()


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


# --- FP Table 9: BAB returns and the TED spread ------------------------------------

# FP use White standard errors here (Newey-West with 0 lags is the same thing).
# Their column 2 also controls for lagged inflation and a short volatility
# strategy, which we don't have.
X = pd.DataFrame({
    "lagged TED": ted_level.shift(1),
    "change in TED": ted_level - ted_level.shift(1),
    "beta spread": (bab["beta_H"] - bab["beta_L"]) / (bab["beta_H"] * bab["beta_L"]),
    "lagged BAB": bab["bab"].shift(1),
    "market return": factors["mktrf"],
})
y = subsample(bab["bab"], TED_START, FP_END)
table9 = coef_table(y, X, {"(1)": ["lagged TED", "change in TED"],
                           "(2)": ["lagged TED", "change in TED", "beta spread", "lagged BAB", "market return"]},
                    lags=0)
save_table(table9, "ted_fp_table9")

# --- FP Table 10: beta compression ---------------------------------------------------

# TED volatility terciles (full sample breakpoints), using the previous month's
# volatility so it is known when the month starts. P1 = low, P3 = high TED vol.
vol_prev = subsample(ted_vol.shift(1), TED_START, FP_END)
group = pd.qcut(vol_prev, 3, labels=["P1", "P2", "P3"])
dummies = pd.get_dummies(group).astype(float)

# Panel A: dispersion of the FP-betas each month
betas = pd.read_parquet(os.path.join(DATA_DIR, "betas.parquet"), columns=["month", "beta_fp"]).dropna()
betas["month"] = pd.PeriodIndex(betas["month"], freq="M")
g = betas.groupby("month")["beta_fp"]
dispersion = pd.DataFrame({
    "standard deviation": g.std(),
    "mean absolute deviation": g.apply(lambda b: (b - b.mean()).abs().mean()),
    "interquintile range": g.quantile(0.8) - g.quantile(0.2),
})
panel_a = {}
for col in dispersion.columns:
    data = pd.concat([dispersion[col], dummies], axis=1).dropna()
    res = sm.OLS(data[col], data[dummies.columns]).fit(cov_type="HAC", cov_kwds={"maxlags": 60})
    diff = res.t_test("P3 - P1 = 0")
    out = {"all": data[col].mean()}
    out.update(res.params.to_dict())
    out["P3 minus P1"] = float(diff.effect[0])
    out["t (P3 minus P1)"] = float(diff.tvalue[0, 0])
    panel_a[col] = out
save_table(pd.DataFrame(panel_a).round(2), "ted_fp_table10a_dispersion")

# Panel D: BAB's market beta in each TED volatility regime (NW with 60 lags, as FP)
panel_d = {}
for model, controls in {"CAPM": [], "three factors": ["smb", "hml"], "four factors": ["smb", "hml", "umd"]}.items():
    X = dummies.mul(factors["mktrf"].reindex(dummies.index), axis=0)
    X = pd.concat([X, factors[controls].reindex(dummies.index)], axis=1)
    data = pd.concat([bab["bab"], X], axis=1).dropna()
    res = sm.OLS(data["bab"], sm.add_constant(data.iloc[:, 1:])).fit(cov_type="HAC", cov_kwds={"maxlags": 60})
    diff = res.t_test("P3 - P1 = 0")
    row = {"alpha (%)": f"{res.params['const'] * 100:.2f} [{res.tvalues['const']:.2f}]"}
    for d in dummies.columns:
        row[d] = f"{res.params[d]:.2f} [{res.tvalues[d]:.2f}]"
    row["P3 minus P1"] = f"{float(diff.effect[0]):.2f} [{float(diff.tvalue[0, 0]):.2f}]"
    panel_d[model] = row
save_table(pd.DataFrame(panel_d).T, "ted_fp_table10d_conditional_beta")

# --- NV Table 4: is it the betas or the funding constraints? -----------------------

# realized one-month beta of each BAB leg: Dimson beta (today's plus yesterday's
# market) from the leg's daily returns over the month it is held
weights = pd.read_parquet(os.path.join(DATA_DIR, "bab_weights.parquet"))
weights["month"] = pd.PeriodIndex(weights["month"], freq="M")
mkt = (ff["mktrf"]).rename("mkt")
leg_daily = []
for year in range(int(TED_START[:4]), int(NV_END[:4]) + 1):
    d = pd.read_parquet(os.path.join(DATA_DIR, "crsp_daily", f"{year}.parquet"), columns=["permno", "date", "ret"])
    d["month"] = d["date"].dt.to_period("M")
    d = d.dropna().merge(weights, on=["permno", "month"])
    for leg in ["w_low", "w_high"]:
        d[leg + "_ret"] = d[leg] * d["ret"]
    day = d.groupby("date")[["w_low_ret", "w_high_ret", "w_low", "w_high"]].sum()
    # stocks without a return that day drop out, so rescale by the weight that is left
    leg_daily.append(pd.DataFrame({"low": day["w_low_ret"] / day["w_low"],
                                   "high": day["w_high_ret"] / day["w_high"]}))
leg_daily = pd.concat(leg_daily).sub(ff["rf"], axis=0).dropna()
leg_daily["mkt"] = mkt
leg_daily["mkt lag"] = mkt.shift(1)


def dimson_beta(df, col):
    res = sm.OLS(df[col], sm.add_constant(df[["mkt", "mkt lag"]])).fit()
    return res.params["mkt"] + res.params["mkt lag"]


realized = leg_daily.groupby(leg_daily.index.to_period("M")).apply(
    lambda df: dimson_beta(df, "high") - dimson_beta(df, "low"))

fp_spread = bab["beta_H"] - bab["beta_L"]
# NV scale the predictors to mean 0 and std 1 over the sample, so a slope is the
# effect of a one standard deviation change
X = pd.DataFrame({"TED vol": ted_vol.shift(1), "TED": ted_level.shift(1),
                  "log vol ratio": vol_ratio.shift(1), "FP-beta spread": fp_spread,
                  "lagged realized spread": realized.shift(1)})
X = subsample(X, TED_START, NV_END)
X = (X - X.mean()) / X.std()

y = subsample(fp_spread, TED_START, NV_END)
panel_a = coef_table(y, X, {"(1)": ["TED vol"], "(2)": ["TED"], "(3)": ["TED vol", "TED"],
                            "(4)": ["log vol ratio"], "(5)": ["TED vol", "log vol ratio"],
                            "(6)": ["TED", "log vol ratio"]}, lags=60)
save_table(panel_a, "ted_nv_table4a_fp_beta_spread")

y = subsample(realized, TED_START, NV_END)
panel_b = coef_table(y, X, {"(1)": ["TED vol"], "(2)": ["TED"], "(3)": ["log vol ratio"],
                            "(4)": ["FP-beta spread"], "(5)": ["lagged realized spread"],
                            "(6)": ["TED vol", "TED", "log vol ratio", "FP-beta spread", "lagged realized spread"]},
                    lags=60)
save_table(panel_b, "ted_nv_table4b_realized_beta_spread")
