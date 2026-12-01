# Step 7: BAB in US Treasury bonds (FP Section 4.2, Table 6), plus the Novy-Marx &
# Velikov style checks that carry over to bonds. NV only look at stocks, so the
# second part is our own extension.
#
# FP use the CRSP Fama bond portfolios: seven maturity buckets (1-12 months,
# 13-24, 25-36, 37-48, 49-60, 61-120 and over 120). We don't have CRSP Treasuries,
# so we build the buckets from the Fed's zero-coupon yield curve (Gurkaynak, Sack
# and Wright 2007, data/feds200628.csv). Each bucket is a par coupon bond with
# maturity in the middle of the bucket (15 years for the open-ended last bucket).
# At the end of each month we price the bond off that month's curve and reprice it
# a month later off the next curve. That gives a monthly total return per bucket.
#
# Betas use FP's rule for monthly data: 1-year rolling volatility and 5-year
# rolling correlation (at least 12 and 36 months) with the equal-weighted bond
# market. FP's Table 6 ex-ante betas (0.14 for the shortest bucket) are only
# possible without shrinkage towards one, so bond betas are not shrunk.
#
# As a check we also run FP's Table 6 on CRSP's monthly Treasury indexes (real bonds at
# fixed maturities of 1 to 30 years), which our WRDS subscription does include.
# Last, we check how much of Treasury BAB is a bet on the 2s10s curve steepening, and
# how much of its average return is carry and rolldown.
#
# Outputs: bonds_* tables and fig7_treasury_bab, plus data/treasury_*.parquet for
# the TED spread tests in step 8

import os

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

from helpers import (BLUE, DATA_DIR, FP_END, GREY, ORANGE, POST_END, POST_START, drift,
                     load_bab, load_factors, plot_style, regress, save_fig, save_table,
                     subsample)

# bucket name -> maturity in years of the bond we use for it
BUCKETS = {"P1 (1-12m)": 0.5, "P2 (13-24m)": 1.5, "P3 (25-36m)": 2.5, "P4 (37-48m)": 3.5,
           "P5 (49-60m)": 4.5, "P6 (61-120m)": 7.5, "P7 (>120m)": 15}
VOL_WINDOW, VOL_MIN = 12, 12
CORR_WINDOW, CORR_MIN = 60, 36
BOND_START = "1961-07"   # first full month of the Fed curve

factors = load_factors()
rf = factors["rf"]

# --- Treasury bucket returns from the yield curve ----------------------------------

daily_curve = pd.read_csv(os.path.join(DATA_DIR, "feds200628.csv"), skiprows=9,
                          parse_dates=["Date"], index_col="Date")
daily_curve = daily_curve.dropna(subset=["BETA0"])
# before 1980 the Fed fits the simpler Nelson-Siegel curve, which is BETA3 = 0
daily_curve["BETA3"] = daily_curve["BETA3"].fillna(0)
daily_curve["TAU2"] = daily_curve["TAU2"].fillna(1)
# curve on the last trading day of each month
curve = daily_curve.groupby(daily_curve.index.to_period("M")).last()


def zero_yield(n, c):
    """Svensson (1994) zero-coupon yield for maturity n years (continuously
    compounded, decimal). c is one row of the Fed's curve parameters."""
    x1, x2 = n / c["TAU1"], n / c["TAU2"]
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return (c["BETA0"] + c["BETA1"] * f1 + c["BETA2"] * f2 + c["BETA3"] * f3) / 100


def discount(n, c):
    return np.exp(-n * zero_yield(n, c))


def par_coupon(n, c):
    """Annual coupon (paid semi-annually) that prices an n-year bond at par on curve c."""
    d = discount(np.arange(n, 0, -0.5), c)
    return 2 * (1 - d[0]) / d.sum()


def par_bond_return(n, c0, c1, dt=1 / 12):
    """Return on a bond with n years to maturity that pays a semi-annual coupon set
    so that it is priced at par on curve c0, repriced dt years later on curve c1."""
    times = np.arange(n, 0, -0.5)          # coupon dates in years, maturity first
    coupon = par_coupon(n, c0)
    d1 = discount(times - dt, c1)
    return coupon / 2 * d1.sum() + d1[0] - 1


months = curve.index
returns = {}
for name, n in BUCKETS.items():
    # the Fed only reports the curve out to the longest bond it was fitted on
    # (7 years before the 1970s), so skip months where n is beyond that
    available = curve[f"SVENY{int(np.ceil(n)):02d}"].notna()
    r = [np.nan] + [par_bond_return(n, curve.loc[months[i - 1]], curve.loc[months[i]])
                    if available[months[i - 1]] else np.nan for i in range(1, len(months))]
    returns[name] = r
bonds = pd.DataFrame(returns, index=months)
bonds = bonds.sub(rf.reindex(bonds.index), axis=0)   # excess over the 1-month T-bill
bonds = subsample(bonds, BOND_START, POST_END)
market = bonds.mean(axis=1).rename("bond market")    # equal-weighted, as in FP Table 6

# --- betas and BAB ----------------------------------------------------------------

def bond_betas(excess, market):
    """FP's betas for monthly data: 1-year volatility times 5-year correlation."""
    log_x, log_m = np.log1p(excess), np.log1p(market)
    vol = log_x.rolling(VOL_WINDOW, min_periods=VOL_MIN).std()
    mkt_vol = log_m.rolling(VOL_WINDOW, min_periods=VOL_MIN).std()
    corr = log_x.rolling(CORR_WINDOW, min_periods=CORR_MIN).corr(log_m)
    return corr * vol.div(mkt_vol, axis=0)


beta = bond_betas(bonds, market)


def leg_weights(b, scheme):
    """rank = FP rank weights, thirds = equal weights in the bottom and top third,
    extremes = only the shortest and the longest bucket available."""
    if scheme == "rank":
        dev = b.rank() - b.rank().mean()
        w_low, w_high = (-dev).clip(lower=0), dev.clip(lower=0)
    elif scheme == "thirds":
        w_low = (b <= b.quantile(1 / 3)).astype(float)
        w_high = (b >= b.quantile(2 / 3)).astype(float)
    else:
        w_low, w_high = (b == b.min()).astype(float), (b == b.max()).astype(float)
    return w_low / w_low.sum(), w_high / w_high.sum()


rows = []
prev = {}
rank_weights = {}   # holding month -> (w_low, w_high), for the daily leg returns below
for t in range(len(bonds) - 1):
    month, b = bonds.index[t], beta.iloc[t]
    r_next = bonds.iloc[t + 1]
    b = b[b.notna() & r_next.notna()]
    if len(b) < 3:
        continue
    for scheme in ["rank", "thirds", "extremes"]:
        w_low, w_high = leg_weights(b, scheme)
        beta_L, beta_H = (w_low * b).sum(), (w_high * b).sum()
        r_L, r_H = (w_low * r_next[b.index]).sum(), (w_high * r_next[b.index]).sum()

        # dollar positions per $1 of BAB, and the trading needed to get there
        pos = w_low / beta_L - w_high / beta_H
        pos = pos[pos != 0]
        turnover = np.nan
        if scheme in prev:
            old_pos, old_ret = prev[scheme]
            turnover = pos.sub(drift(old_pos, old_ret), fill_value=0).abs().sum()
        prev[scheme] = (pos, r_next[pos.index] + rf.get(month + 1, 0))
        if scheme == "rank":
            rank_weights[month + 1] = (w_low, w_high)

        rows.append({"scheme": scheme, "month": month + 1, "bab": r_L / beta_L - r_H / beta_H,
                     "r_L": r_L, "r_H": r_H, "beta_L": beta_L, "beta_H": beta_H,
                     "long $": 1 / beta_L, "short $": 1 / beta_H, "turnover": turnover})
bab = pd.DataFrame(rows).set_index("month")
bab.index = pd.PeriodIndex(bab.index, freq="M")
fp_bab = bab[bab["scheme"] == "rank"].copy()

# --- realized one-month beta of each leg, from daily returns ------------------------

# Same par bonds, priced every day instead of every month. Only needed for the TED
# tests, which start in 1986. We don't subtract the T-bill rate: it hardly moves
# within a month, so it doesn't change a one-month beta. Treasuries trade every day,
# so a plain beta is fine here (no Dimson correction like for stocks).
days = daily_curve[daily_curve.index >= "1985-12-01"]
day_rows = days.to_dict("records")
gaps = days.index.to_series().diff().dt.days / 365.25
daily = {}
for name, n in BUCKETS.items():
    daily[name] = [np.nan] + [par_bond_return(n, day_rows[i - 1], day_rows[i], gaps.iloc[i])
                              for i in range(1, len(days))]
daily = pd.DataFrame(daily, index=days.index)
daily_market = daily.mean(axis=1)

realized = {}
for month, d in daily.groupby(daily.index.to_period("M")):
    if month not in rank_weights:
        continue
    w_low, w_high = rank_weights[month]
    m = daily_market[d.index]
    leg_beta = lambda w: (d[w.index] @ w).cov(m) / m.var()
    realized[month] = leg_beta(w_high) - leg_beta(w_low)
fp_bab["realized spread"] = pd.Series(realized)

# save what step 8 needs (months stored as dates, parquet can't hold Periods)
for name, df in {"treasury_monthly": pd.concat([bonds, market], axis=1),
                 "treasury_betas": beta,
                 "treasury_bab": fp_bab[["bab", "beta_L", "beta_H", "realized spread"]]}.items():
    df.set_index(df.index.to_timestamp()).to_parquet(os.path.join(DATA_DIR, name + ".parquet"))

# --- FP Table 6 ---------------------------------------------------------------------


def table6(bonds, beta, bab, market, start, end):
    table = {}
    excess = subsample(bonds, start, end).copy()
    excess["BAB"] = subsample(bab, start, end)
    for col in excess.columns:
        r = excess[col].dropna()
        fit = regress(r, market)
        table[col] = {
            "excess return": r.mean() * 100,
            "  t": r.mean() / r.std() * np.sqrt(len(r)),
            "alpha": fit.params["const"] * 100, "  t (alpha)": fit.tvalues["const"],
            "beta (ex ante)": 0.0 if col == "BAB" else subsample(beta[col], start, end).mean(),
            "beta (realized)": fit.params["bond market"],
            "volatility (%/yr)": r.std() * np.sqrt(12) * 100,
            "Sharpe ratio": r.mean() / r.std() * np.sqrt(12),
            "months": len(r),
        }
    return pd.DataFrame(table).round(2)


first_month = str(fp_bab.index.min())
save_table(table6(bonds, beta, fp_bab["bab"], market, first_month, FP_END), "bonds_table6_treasury_bab")
save_table(table6(bonds, beta, fp_bab["bab"], market, POST_START, POST_END), "bonds_table6_post_2012")

# --- check: the same BAB on CRSP's Treasury indexes ---------------------------------

# CRSP's monthly Treasury indexes are returns on real bonds (the one closest to 1, 2,
# 5, 7, 10, 20 and 30 years to maturity) instead of bonds priced off a fitted curve.
# They are not FP's maturity buckets (nothing under a year), but they start in 1941,
# so this version can start in January 1952 like FP. They end in December 2024.
CRSP_END = "2024-12"
crsp_tsy = pd.read_parquet(os.path.join(DATA_DIR, "crsp_treasury_indexes.parquet"))
crsp_tsy.index = crsp_tsy.pop("date").dt.to_period("M")
crsp_tsy.columns = ["1y", "2y", "5y", "7y", "10y", "20y", "30y"]
crsp_bonds = crsp_tsy.sub(rf.reindex(crsp_tsy.index), axis=0)
crsp_market = crsp_bonds.mean(axis=1).rename("bond market")
crsp_beta = bond_betas(crsp_bonds, crsp_market)

crsp_bab = {}
for t in range(len(crsp_bonds) - 1):
    b, r_next = crsp_beta.iloc[t], crsp_bonds.iloc[t + 1]
    b = b[b.notna() & r_next.notna()]
    if len(b) < 3:
        continue
    w_low, w_high = leg_weights(b, "rank")
    beta_L, beta_H = (w_low * b).sum(), (w_high * b).sum()
    r_L, r_H = (w_low * r_next[b.index]).sum(), (w_high * r_next[b.index]).sum()
    crsp_bab[crsp_bonds.index[t + 1]] = r_L / beta_L - r_H / beta_H
crsp_bab = pd.Series(crsp_bab)

save_table(table6(crsp_bonds, crsp_beta, crsp_bab, crsp_market, "1952-01", FP_END),
           "bonds_table6_crsp_indexes")
save_table(table6(crsp_bonds, crsp_beta, crsp_bab, crsp_market, POST_START, CRSP_END),
           "bonds_table6_crsp_indexes_post_2012")

# both versions side by side on the months they share
rows = {}
for label, (start, end) in {f"{first_month[:4]}-2012": (first_month, FP_END), "2012-2024": (POST_START, CRSP_END)}.items():
    ours, crsp = subsample(fp_bab["bab"], start, end), subsample(crsp_bab, start, end)
    rows[label] = {
        "mean, Fed curve": ours.mean() * 100,
        "t, Fed curve": ours.mean() / ours.std() * np.sqrt(len(ours)),
        "mean, CRSP indexes": crsp.mean() * 100,
        "t, CRSP indexes": crsp.mean() / crsp.std() * np.sqrt(len(crsp)),
        "corr of the two BABs": ours.corr(crsp),
        "corr of the two bond markets": subsample(market, start, end).corr(subsample(crsp_market, start, end)),
        "months": len(ours),
    }
save_table(pd.DataFrame(rows).T.round(2), "bonds_crsp_vs_fed_curve")

# --- NV style checks (our extension) -----------------------------------------------

equity_bab = load_bab("bab")["bab"]
names = {"rank": "rank weights (FP)", "thirds": "equal weights in thirds", "extremes": "shortest vs longest bucket"}
for label, (start, end) in {"fp_sample": (first_month, FP_END), "post_2012": (POST_START, POST_END)}.items():
    rows = {}
    for scheme, name in names.items():
        s = subsample(bab[bab["scheme"] == scheme], start, end)
        fit = regress(s["bab"], market)
        both = regress(s["bab"], pd.concat([market, factors["mktrf"]], axis=1))
        # the long leg is levered with borrowed money: how much above the T-bill
        # rate could that borrowing cost before BAB's average return is gone?
        borrowed = s["long $"] - s["short $"]
        rows[name] = {
            "mean": s["bab"].mean() * 100,
            "t": s["bab"].mean() / s["bab"].std() * np.sqrt(len(s)),
            "Sharpe": s["bab"].mean() / s["bab"].std() * np.sqrt(12),
            "alpha": fit.params["const"] * 100, "t(alpha)": fit.tvalues["const"],
            "bond beta": fit.params["bond market"], "stock market beta": both.params["mktrf"],
            "corr with rank BAB": s["bab"].corr(subsample(fp_bab["bab"], start, end)),
            "corr with stock BAB": s["bab"].corr(equity_bab),
            "long $": s["long $"].mean(), "short $": s["short $"].mean(),
            "max long $": s["long $"].max(),
            "turnover (%/yr)": s["turnover"].mean() / 2 * 12 * 100,
            "break-even cost (bp per $ traded)": s["bab"].mean() / s["turnover"].mean() * 1e4,
            "break-even borrowing spread (bp/yr)": s["bab"].mean() / borrowed.mean() * 12 * 1e4,
        }
    save_table(pd.DataFrame(rows).T.round(2), f"bonds_nv_checks_{label}")

# does the hedge hold? ex-ante vs realized betas of the two legs (like NV test 3a)
rows = {}
for label, (start, end) in {f"{first_month[:4]}-2012": (first_month, FP_END), "2012-2025": (POST_START, POST_END)}.items():
    s = subsample(fp_bab, start, end)
    rows[label] = {
        "beta_L ex ante": s["beta_L"].mean(), "beta_L realized": regress(s["r_L"], market).params["bond market"],
        "beta_H ex ante": s["beta_H"].mean(), "beta_H realized": regress(s["r_H"], market).params["bond market"],
        "BAB realized beta": regress(s["bab"], market).params["bond market"],
    }
save_table(pd.DataFrame(rows).T.round(2), "bonds_leg_betas")

# is Treasury BAB just a bet on the curve steepening? It is long short bonds and short
# long bonds (with more dollars long), so it should gain when the 2s10s slope rises.
# FP only control for the bond market, so we add the monthly change in the slope
# (10-year minus 2-year zero yield from the same Fed curve, in basis points). We also
# add last month's slope level (demeaned, so the alpha stays comparable): a steepener
# earns more just from holding the trade when the curve is already steep (carry).
# The Fed's 10-year yield starts in August 1971, so the first sample starts there.
slope = (curve["SVENY10"] - curve["SVENY02"]) * 100
slope_change = slope.diff().rename("change in 2s10s (bp)")
rows = {}
for label, (start, end) in {"1971-2012": ("1971-09", FP_END), "2012-2025": (POST_START, POST_END)}.items():
    y = subsample(fp_bab["bab"], start, end) * 100
    lagged = subsample(slope.shift(1), start, end)
    lagged = (lagged - lagged.mean()).rename("lagged 2s10s (bp)")
    market_only = regress(y, market * 100)
    fit = regress(y, pd.concat([market * 100, slope_change, lagged], axis=1))
    rows[label] = {
        "alpha, bond market only": market_only.params["const"],
        "t (bond market only)": market_only.tvalues["const"],
        "R2 (bond market only)": market_only.rsquared,
        "alpha": fit.params["const"], "t(alpha)": fit.tvalues["const"],
        "bond market": fit.params["bond market"], "t(bond market)": fit.tvalues["bond market"],
        "change in 2s10s (bp)": fit.params["change in 2s10s (bp)"],
        "t(change in 2s10s)": fit.tvalues["change in 2s10s (bp)"],
        "lagged 2s10s (bp)": fit.params["lagged 2s10s (bp)"],
        "t(lagged 2s10s)": fit.tvalues["lagged 2s10s (bp)"],
        "R2": fit.rsquared, "months": int(fit.nobs),
    }
save_table(pd.DataFrame(rows).T.round(4), "bonds_curve_slope")

# The slope change explains how BAB moves, not its average return. The other candidate
# is carry and rolldown: if the curve didn't move at all, each bond would still earn
# its coupon (carry) plus a price gain from rolling down to a shorter maturity on an
# upward sloping curve (rolldown). We get both at once by repricing each bucket's bond
# a month later on the same curve. Funding is the T-bill rate for the holding month,
# which is known when the month starts. BAB's carry is that times BAB's own positions
# (w_low / beta_L long, w_high / beta_H short), so it is known at the end of month
# t-1 and we use it to predict the BAB return in month t.
rates = pd.read_parquet(os.path.join(DATA_DIR, "sofr_daily.parquet")).set_index("date")
sofr = rates["sofr"].groupby(rates.index.to_period("M")).last() / 100   # month end, annual

total, coupon = {}, {}   # holding month -> one value per bucket
for name, n in BUCKETS.items():
    available = curve[f"SVENY{int(np.ceil(n)):02d}"].notna()
    total[name] = {m + 1: par_bond_return(n, curve.loc[m], curve.loc[m]) for m in curve.index[available]}
    coupon[name] = {m + 1: par_coupon(n, curve.loc[m]) / 12 for m in curve.index[available]}
total, coupon = pd.DataFrame(total), pd.DataFrame(coupon)

rows = {}
for month, (w_low, w_high) in rank_weights.items():
    pos = w_low / fp_bab.loc[month, "beta_L"] - w_high / fp_bab.loc[month, "beta_H"]
    borrowed = pos.sum()   # BAB is long more dollars than it is short
    rows[month] = {
        "carry + roll": (pos * total.loc[month, pos.index]).sum() - borrowed * rf[month],
        "carry": (pos * coupon.loc[month, pos.index]).sum() - borrowed * rf[month],
        "carry + roll (SOFR funding)": (pos * total.loc[month, pos.index]).sum()
                                       - borrowed * sofr.get(month - 1, np.nan) / 12,
    }
carry = pd.DataFrame(rows).T * 100   # % per month
carry.index = pd.PeriodIndex(carry.index, freq="M")
carry["rolldown"] = carry["carry + roll"] - carry["carry"]

# 1) compare the means: how much of BAB's average return was known in advance?
samples = {f"{first_month[:4]}-2012": (first_month, FP_END), "2012-2025": (POST_START, POST_END),
           "2018-2025": ("2018-05", POST_END)}
rows = {}
for label, (start, end) in samples.items():
    c = subsample(carry, start, end)
    rows[label] = {"realized BAB": subsample(fp_bab["bab"], start, end).mean() * 100,
                   "ex ante carry + roll": c["carry + roll"].mean(),
                   "  of which carry": c["carry"].mean(), "  of which rolldown": c["rolldown"].mean(),
                   "corr with lagged 2s10s level": c["carry + roll"].corr(slope.shift(1)),
                   "months": len(c)}
rows["2018-2025"]["ex ante carry + roll, SOFR funding"] = subsample(carry, "2018-05", POST_END)["carry + roll (SOFR funding)"].mean()
save_table(pd.DataFrame(rows).T.round(3), "bonds_carry_means")

# 2) does carry predict BAB once the bond market and the slope change are in?
# Carry and the lagged slope are demeaned so the alpha stays comparable.
regs = {}
for label, (start, end), carry_col in [("1971-2012", ("1971-09", FP_END), "carry + roll"),
                                       ("2012-2025", (POST_START, POST_END), "carry + roll"),
                                       ("2018-2025, T-bill", ("2018-05", POST_END), "carry + roll"),
                                       ("2018-2025, SOFR", ("2018-05", POST_END), "carry + roll (SOFR funding)")]:
    X = pd.DataFrame({"bond market": market * 100, "change in 2s10s (bp)": slope_change,
                      "carry + roll t-1 (%)": carry[carry_col], "lagged 2s10s (bp)": slope.shift(1)})
    X = subsample(X, start, end).dropna()
    X[["carry + roll t-1 (%)", "lagged 2s10s (bp)"]] -= X[["carry + roll t-1 (%)", "lagged 2s10s (bp)"]].mean()
    y = subsample(fp_bab["bab"], start, end) * 100
    for spec, cols in {"(1)": ["bond market", "carry + roll t-1 (%)"],
                       "(2)": ["bond market", "change in 2s10s (bp)", "carry + roll t-1 (%)"],
                       "(3)": ["bond market", "change in 2s10s (bp)", "carry + roll t-1 (%)", "lagged 2s10s (bp)"]}.items():
        fit = regress(y, X[cols])
        col = {k: f"{fit.params[k]:.4f} [{fit.tvalues[k]:.2f}]" for k in fit.params.index}
        col["R2 (%)"] = f"{fit.rsquared * 100:.1f}"
        col["months"] = str(int(fit.nobs))
        regs[f"{label} {spec}"] = col
order = ["const", "bond market", "change in 2s10s (bp)", "carry + roll t-1 (%)", "lagged 2s10s (bp)", "R2 (%)", "months"]
save_table(pd.DataFrame(regs).reindex(order).rename(index={"const": "alpha (%)"}).fillna(""), "bonds_carry_regressions")

# --- figure ---------------------------------------------------------------------------

plot_style()
fig, ax = plt.subplots()
s = subsample(fp_bab["bab"], first_month, POST_END)
ax.plot(s.index.to_timestamp(), (1 + s).cumprod(), color=BLUE, label="Treasury BAB")
m = subsample(market, first_month, POST_END)
ax.plot(m.index.to_timestamp(), (1 + m).cumprod(), color=ORANGE, linestyle="--",
        label="equal-weighted Treasury market (excess)")
ax.axvline(pd.Timestamp(POST_START), color=GREY, linestyle=":", linewidth=1)
ax.set_yscale("log")
ax.set_yticks([1, 1.5, 2, 3])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylabel("value of $1 (log scale)")
ax.set_title("BAB in US Treasuries", loc="left")
ax.legend()
save_fig(fig, "fig7_treasury_bab")
