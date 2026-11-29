# Downloads everything we need from WRDS into ./data
#
# usage:  python pull_wrds_data.py --user YOUR_USER --start 1925 --end 2025
#
# The daily file is pulled one year at a time (it is ~27 GB in full) and each
# year is saved as its own parquet file, so if the connection drops you can
# just rerun the same command and it skips the years that are already done.

import argparse
import os

import pandas as pd
import wrds

DATA_DIR = "data"

# CIZ (v2) version of the usual shrcd 10/11, exchcd 1/2/3 common stock filter
COMMON_STOCK_FILTER = """
    sharetype = 'NS' AND securitytype = 'EQTY' AND securitysubtype = 'COM'
    AND usincflg = 'Y' AND issuertype IN ('ACOR', 'CORP')
    AND primaryexch IN ('N', 'A', 'Q')
    AND conditionaltype = 'RW' AND tradingstatusflg = 'A'
"""


def pull_daily(db, start, end):
    out_dir = os.path.join(DATA_DIR, "crsp_daily")
    os.makedirs(out_dir, exist_ok=True)

    for year in range(start, end + 1):
        path = os.path.join(out_dir, f"{year}.parquet")
        if os.path.exists(path):
            print(f"daily {year}: already have it, skipping")
            continue

        sql = f"""
            SELECT permno, dlycaldt AS date, dlyret AS ret, dlyprc AS prc,
                   dlyhigh AS high, dlylow AS low, dlyvol AS vol
            FROM crsp.dsf_v2
            WHERE dlycaldt BETWEEN '{year}-01-01' AND '{year}-12-31'
            AND {COMMON_STOCK_FILTER}
        """
        df = db.raw_sql(sql, date_cols=["date"])

        # smaller types so the files (and later the beta step) use less memory
        df["permno"] = df["permno"].astype("int32")
        for col in ["ret", "prc", "high", "low", "vol"]:
            df[col] = df[col].astype("float32")

        df.to_parquet(path, index=False)
        print(f"daily {year}: {len(df):,} rows")


def pull_monthly(db):
    sql = f"""
        SELECT permno, mthcaldt AS date, mthret AS ret, mthcap AS cap,
               mthprc AS prc, primaryexch
        FROM crsp.msf_v2
        WHERE {COMMON_STOCK_FILTER}
    """
    df = db.raw_sql(sql, date_cols=["date"])
    df["permno"] = df["permno"].astype("int32")
    df.to_parquet(os.path.join(DATA_DIR, "crsp_monthly.parquet"), index=False)
    print(f"monthly CRSP: {len(df):,} rows, {df['date'].min()} to {df['date'].max()}")


def pull_factors(db):
    ff_daily = db.raw_sql("SELECT date, mktrf, smb, hml, rf FROM ff.factors_daily",
                          date_cols=["date"])
    ff_daily.to_parquet(os.path.join(DATA_DIR, "ff_daily.parquet"), index=False)
    print(f"FF daily: {len(ff_daily):,} rows")

    # FF3 + momentum, goes back to 1926 (the five factor table only starts in 1963)
    ff3 = db.raw_sql("SELECT date, mktrf, smb, hml, umd, rf FROM ff.factors_monthly",
                     date_cols=["date"])
    ff3.to_parquet(os.path.join(DATA_DIR, "ff3_monthly.parquet"), index=False)
    print(f"FF3 monthly: {len(ff3):,} rows")

    ff5 = db.raw_sql("SELECT date, mktrf, smb, hml, rmw, cma, umd, rf FROM ff.fivefactors_monthly",
                     date_cols=["date"])
    ff5.to_parquet(os.path.join(DATA_DIR, "ff5_monthly.parquet"), index=False)
    print(f"FF5 monthly: {len(ff5):,} rows")

    ps = db.raw_sql("SELECT date, ps_vwf FROM ff.liq_ps", date_cols=["date"])
    ps.to_parquet(os.path.join(DATA_DIR, "ps_liq_monthly.parquet"), index=False)
    print(f"PS liquidity: {len(ps):,} rows")


def pull_ted(db):
    # TED spread (3-month LIBOR minus 3-month T-bill), daily, from the Fed's H.15
    # rates on WRDS. It starts in 1986 and stops in January 2022, when the Fed
    # stopped its LIBOR based series (LIBOR was being phased out).
    ted = db.raw_sql("SELECT date, tedrate AS ted FROM frb.rates_daily WHERE tedrate IS NOT NULL",
                     date_cols=["date"])
    ted.to_parquet(os.path.join(DATA_DIR, "ted_daily.parquet"), index=False)
    print(f"TED spread: {len(ted):,} days, {ted['date'].min()} to {ted['date'].max()}")


def pull_treasury_indexes(db):
    # CRSP monthly Treasury indexes: returns on the bond closest to 1, 2, 5, 7, 10,
    # 20 and 30 years to maturity. Used in step 7 to check the Treasury BAB we build
    # from the Fed yield curve. FP's Fama bond portfolios are in the full CRSP
    # Treasury database, which our WRDS subscription doesn't include.
    tsy = db.raw_sql("""
        SELECT caldt AS date, b1ret, b2ret, b5ret, b7ret, b10ret, b20ret, b30ret
        FROM crsp.mcti
        WHERE b1ret IS NOT NULL
    """, date_cols=["date"])
    tsy.to_parquet(os.path.join(DATA_DIR, "crsp_treasury_indexes.parquet"), index=False)
    print(f"CRSP Treasury indexes: {len(tsy):,} months, {tsy['date'].min()} to {tsy['date'].max()}")


def pull_sofr():
    # SOFR (overnight repo rate secured by Treasuries), the 3-month and 4-week T-bill
    # rates, and the rate the Fed pays banks on reserves (IOER until July 2021, IORB
    # after), daily, from FRED. Not on WRDS, but FRED needs no login. Used in step 8
    # as a stand-in for the TED spread after LIBOR. FRED marks missing days with "."
    def fred(series):
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + series
        df = pd.read_csv(url, na_values=".", parse_dates=["observation_date"], index_col=0)
        return df.iloc[:, 0]

    reserves = pd.concat([fred("IOER"), fred("IORB")]).sort_index()
    rates = pd.DataFrame({"sofr": fred("SOFR"), "tbill_3m": fred("DTB3"), "tbill_4wk": fred("DTB4WK"),
                          "reserve_rate": reserves[~reserves.index.duplicated()]}).dropna()
    rates.index.name = "date"
    rates.reset_index().to_parquet(os.path.join(DATA_DIR, "sofr_daily.parquet"), index=False)
    print(f"SOFR and other rates: {len(rates):,} days, {rates.index.min()} to {rates.index.max()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True)
    parser.add_argument("--start", type=int, default=1925)
    parser.add_argument("--end", type=int, default=2025)
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    db = wrds.Connection(wrds_username=args.user)

    # small tables first so a dropped connection during the daily pull costs less
    pull_factors(db)
    pull_ted(db)
    pull_treasury_indexes(db)
    pull_sofr()
    pull_monthly(db)
    pull_daily(db, args.start, args.end)

    db.close()
    print("done")
