# Step 6: out-of-sample check. Does BAB still work after FP's sample ends
# (April 2012 to 2025)? FP was circulated from 2010 and published in 2014, so this
# period is both out of sample and mostly after publication.

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helpers import (BLUE, DATA_DIR, FP_END, FP_START, GREY, NV_END, NV_START, ORANGE, POST_END, POST_START,
                     load_aqr_bab, load_bab, load_deciles, load_factors, plot_style,
                     portfolio_table, regress, save_fig, save_table, strategy_table, subsample,
                     summary_stats)

factors = load_factors()
aqr = load_aqr_bab()
bab = load_bab("bab")
bab_value = load_bab("bab_value")
bab_cap = load_bab("bab_rank_cap")
# NV's directly hedged BAB (built in step 5)
hedged = pd.read_parquet(os.path.join(DATA_DIR, "directly_hedged_bab.parquet"))
hedged.index = hedged.index.to_period("M")

strategies = {
    "BAB (ours)": bab["bab"],
    "BAB net of costs": bab["bab"] - bab["cost"],
    "BAB value weighted terciles": bab_value["bab"],
    "BAB rank x cap weighted": bab_cap["bab"],
    "BAB rank x cap weighted, net": bab_cap["bab"] - bab_cap["cost"],
    "directly hedged BAB, EW market": hedged["directly hedged BAB, EW"],
    "directly hedged BAB, VW market": hedged["directly hedged BAB, VW"],
    "AQR BAB": aqr,
}

# --- before vs after publication -------------------------------------------------

tables = []
for period, (start, end) in {"1968-2012": (NV_START, FP_END), "2012-2025": (POST_START, POST_END)}.items():
    t = strategy_table({k: subsample(v, start, end) for k, v in strategies.items()}, factors)
    t.index = pd.MultiIndex.from_product([[period], t.index])
    tables.append(t)
save_table(pd.concat(tables), "post_table1_before_after")

# test whether the mean fell: regress the return on a constant and a dummy for
# months after FP's sample
rows = {}
for name, r in strategies.items():
    r = subsample(r, NV_START, POST_END).dropna()
    post = pd.Series((r.index >= pd.Period(POST_START, "M")).astype(float), index=r.index, name="post")
    fit = regress(r, post)
    rows[name] = {"mean before (%)": fit.params["const"] * 100,
                  "change after (%)": fit.params["post"] * 100, "t(change)": fit.tvalues["post"]}
save_table(pd.DataFrame(rows).T.round(2), "post_table2_change_in_mean")

# --- beta deciles after FP's sample --------------------------------------------------

for weighting in ["ew", "vw"]:
    dec_ret, dec_beta = load_deciles(weighting)
    excess = dec_ret.sub(factors["rf"], axis=0)
    excess.columns = [f"P{d}" for d in excess.columns]
    dec_beta.columns = [f"P{d}" for d in dec_beta.columns]
    excess["BAB"] = bab["bab"]
    save_table(portfolio_table(subsample(excess, POST_START, POST_END),
                               subsample(dec_beta, POST_START, POST_END), factors),
               f"post_table3_deciles_{weighting}_2012_2025")

# --- long-only market portfolios ----------------------------------------------------

# Simple benchmarks: hold every stock in our CRSP universe, equally weighted or
# weighted by last month's market cap. Our VW market should be close to Fama-French's
# market factor. The gap between the two also matters for the directly hedged BAB,
# which hedges with one or the other.
crsp = pd.read_parquet(os.path.join(DATA_DIR, "crsp_monthly.parquet"), columns=["permno", "date", "ret", "cap"])
crsp["month"] = crsp["date"].dt.to_period("M")
crsp = crsp.sort_values(["permno", "month"])
crsp["prev cap"] = crsp.groupby("permno")["cap"].shift(1)
# only use last month's cap if last month is the month right before
crsp.loc[crsp.groupby("permno")["month"].shift(1) != crsp["month"] - 1, "prev cap"] = np.nan
crsp = crsp.dropna(subset=["ret"])

ew = crsp.groupby("month")["ret"].mean()
vw_stocks = crsp.dropna(subset=["prev cap"])
vw = (vw_stocks["ret"] * vw_stocks["prev cap"]).groupby(vw_stocks["month"]).sum() \
    / vw_stocks.groupby("month")["prev cap"].sum()
markets = pd.DataFrame({"equal weighted": ew, "value weighted": vw}).sub(factors["rf"], axis=0).dropna()
markets.set_index(markets.index.to_timestamp()).to_parquet(os.path.join(DATA_DIR, "market_returns.parquet"))

rows = {}
for period, (start, end) in {"1931-2012 (FP)": (FP_START, FP_END), "1968-2019 (NV)": (NV_START, NV_END),
                             "1968-2012": (NV_START, FP_END), "2012-2025": (POST_START, POST_END)}.items():
    m = subsample(markets, start, end)
    for name in markets.columns:
        stats = summary_stats(m[name])
        rows[(period, name)] = {"mean": stats["mean"] * 100, "t": stats["t"], "vol (%/yr)": stats["vol"] * 100,
                                "sharpe": stats["sharpe"], "months": stats["months"]}
    diff = m["value weighted"] - m["equal weighted"]
    stats = summary_stats(diff)
    rows[(period, "value minus equal weighted")] = {"mean": stats["mean"] * 100, "t": stats["t"],
                                                    "vol (%/yr)": stats["vol"] * 100,
                                                    "sharpe": stats["sharpe"], "months": stats["months"]}
    rows[(period, "value weighted")]["corr with FF market"] = m["value weighted"].corr(factors["mktrf"])
table = pd.DataFrame(rows).T.round(2)
table["months"] = table["months"].astype(int)
save_table(table, "post_table4_market_portfolios")

# --- figure: cumulative returns since publication -----------------------------------

plot_style()
fig, ax = plt.subplots()
for name, color, style in [("BAB (ours)", BLUE, "-"), ("BAB net of costs", ORANGE, "-"),
                           ("BAB rank x cap weighted, net", GREY, ":"), ("AQR BAB", GREY, "--")]:
    r = subsample(strategies[name], POST_START, POST_END).dropna()
    ax.plot(r.index.to_timestamp(), (1 + r).cumprod(), color=color, linestyle=style, label=name)
ax.axhline(1, color=GREY, linewidth=0.8)
ax.set_ylabel("value of $1")
ax.set_title("BAB after FP's sample, April 2012 to 2025", loc="left")
ax.legend()
save_fig(fig, "fig5_post_publication")
