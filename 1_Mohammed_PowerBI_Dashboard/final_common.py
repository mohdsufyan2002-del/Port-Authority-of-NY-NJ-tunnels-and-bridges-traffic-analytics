"""
final_common.py  -  shared settings and helpers for the FINAL report (Group 2)
Every person's script imports this file. Keep it in the SAME folder as your script.
You do not need to change anything in this file.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # draw charts without opening windows
import matplotlib.pyplot as plt
from pandas.tseries.holiday import USFederalHolidayCalendar
from dateutil.easter import easter

# ----------------------------------------------------------------------------
# Where the shared data lives (the "shared_data" folder next to the code folders)
# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(os.path.dirname(HERE), "shared_data")
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

FAC_ORDER = ["GWB", "Lincoln", "Holland", "Goethals", "Outerbridge", "Bayonne"]
FAC_NAME = {"GWB": "George Washington Bridge", "Lincoln": "Lincoln Tunnel",
            "Holland": "Holland Tunnel", "Goethals": "Goethals Bridge",
            "Outerbridge": "Outerbridge Crossing", "Bayonne": "Bayonne Bridge"}
FAC_COLOR = {"GWB": "#1F3864", "Lincoln": "#C00000", "Holland": "#ED7D31",
             "Goethals": "#2E8B57", "Outerbridge": "#7030A0", "Bayonne": "#4BACC6"}
NAVY, GREY, RED = "#1F3864", "#7F7F7F", "#C00000"
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAME = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul",
              8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}

COVID_START, COVID_END = pd.Timestamp("2020-03-16"), pd.Timestamp("2021-06-15")
CONGESTION_PRICING_START = pd.Timestamp("2025-01-05")
LAST_FULL_YEAR = 2024                      # 2025 in our data = January-May only

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _find(name):
    for folder in (SHARED, HERE, os.path.join(HERE, "data")):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"\n\nCannot find {name}.\nPut it in the 'shared_data' folder next to your own folder "
        f"(see README.md).\nLooked in: {SHARED}\n")


def load_daily(complete_only=True):
    """One row per facility per day (2013 - May 2025). Adds the FINAL calendar."""
    d = pd.read_csv(_find("daily_facility.csv"), parse_dates=["DATE"], low_memory=False)
    d = flag_closed_days(d)
    if complete_only:
        d = d[d["VALID_DAY"] == 1]
    d = add_final_calendar(d)
    print(f"Loaded daily table: {len(d):,} facility-days, "
          f"{d['DATE'].min():%d %b %Y} to {d['DATE'].max():%d %b %Y}")
    return d


def flag_closed_days(d):
    """
    VALID_DAY = 0 only for facility-days that are partial or closed for reasons other than weather or COVID:
    fewer than half the vehicles of that crossing's median day in the same month, with no snow that day or the
    day before, outside the COVID shutdown. In practice these are the Bayonne Bridge weekend closures during the
    2014-2019 'Raise the Roadway' works and one partial Goethals day (new bridge switch-over, June 2017).
    Snow days and COVID days are KEPT because they are real traffic.
    TOTALS (per year, violations) always use ALL days, so they match the Port Authority's official counts.
    """
    d = d.sort_values(["FAC_G2", "DATE"]).copy()
    med = d.groupby(["FAC_G2", d["DATE"].dt.to_period("M")])["TOTAL"].transform("median")
    prev_snow = d.groupby("FAC_G2")["SNOW_MM"].shift(1).fillna(0)
    bad = ((d["TOTAL"] < 0.5 * med) & (d["SNOW_MM"] < 10) & (prev_snow < 50)
           & ~d["DATE"].between(COVID_START, COVID_END))
    d["VALID_DAY"] = (~bad).astype(int)
    return d


def load_hourly(valid_only=True):
    """One row per facility per hour (2013 - May 2025)."""
    h = pd.read_csv(_find("hourly_facility.csv"), parse_dates=["DATE"], low_memory=False)
    if valid_only:
        dd = flag_closed_days(pd.read_csv(_find("daily_facility.csv"), parse_dates=["DATE"],
                                          usecols=["FAC_G2", "DATE", "TOTAL", "SNOW_MM"]))
        bad = dd[dd["VALID_DAY"] == 0][["FAC_G2", "DATE"]].assign(_BAD=1)
        h = h.merge(bad, on=["FAC_G2", "DATE"], how="left")
        h = h[h["_BAD"].isna()].drop(columns="_BAD")
    h = add_final_calendar(h)
    print(f"Loaded hourly table: {len(h):,} facility-hours")
    return h


def normal_period(df):
    """Drop the COVID period (16 Mar 2020 - 15 Jun 2021) so 'typical' patterns are not distorted."""
    return df[~df["DATE"].between(COVID_START, COVID_END)]


# ----------------------------------------------------------------------------
# FINAL calendar: holidays, holiday eves and NYC events (wider than PPR2)
# ----------------------------------------------------------------------------
def _nth_weekday(year, month, weekday, n):
    """n-th given weekday of a month (weekday: Mon=0 ... Sun=6). n=-1 means last."""
    days = pd.date_range(f"{year}-{month:02d}-01", periods=pd.Timestamp(year, month, 1).days_in_month)
    days = days[days.weekday == weekday]
    return days[n]


# Sources for every event date are listed in EVENT_SOURCES.txt (Frozen Results).
# UN General Assembly: opening day of the general debate (UN documents A/INF/67/1, A/INF/69/1; UN PGA pages). We use
# the first five days of the general debate (Tue-Sat), the 'High-Level Week' with the heaviest motorcade road closures.
UNGA_OPENING = {2013: "2013-09-24", 2014: "2014-09-24", 2015: "2015-09-28",
                2016: "2016-09-20", 2017: "2017-09-19", 2018: "2018-09-25",
                2019: "2019-09-24", 2021: "2021-09-21", 2022: "2022-09-20",
                2023: "2023-09-19", 2024: "2024-09-24"}       # 2020 was virtual


RENAME = {"Birthday of Martin Luther King, Jr.": "Martin Luther King Jr. Day",
          "Washington\u2019s Birthday": "Presidents' Day", "Washington's Birthday": "Presidents' Day",
          "Juneteenth National Independence Day": "Juneteenth",
          "Memorial Day": "Memorial Day", "Columbus Day": "Columbus Day"}


def holiday_table(start=2013, end=2026):
    rows = []
    for rule in USFederalHolidayCalendar().rules:
        for day in rule.dates(f"{start}-01-01", f"{end}-12-31"):
            rows.append((pd.Timestamp(day), RENAME.get(rule.name, rule.name)))
    hol = pd.DataFrame(rows, columns=["DATE", "HOLIDAY"])
    extra = []
    for y in range(start, end + 1):
        tg = hol[(hol["HOLIDAY"] == "Thanksgiving Day") & (hol["DATE"].dt.year == y)]["DATE"]
        if len(tg):
            extra += [(tg.iloc[0] - pd.Timedelta(days=1), "Thanksgiving Eve (Wed)"),
                      (tg.iloc[0] + pd.Timedelta(days=1), "Day after Thanksgiving (Fri)")]
        extra += [(pd.Timestamp(y, 12, 24), "Christmas Eve"),
                  (pd.Timestamp(y, 12, 31), "New Year's Eve"),
                  (pd.Timestamp(easter(y)) - pd.Timedelta(days=2), "Good Friday"),
                  (pd.Timestamp(easter(y)), "Easter Sunday"),
                  (_nth_weekday(y, 5, 6, 1), "Mother's Day")]
    hol = pd.concat([hol, pd.DataFrame(extra, columns=["DATE", "HOLIDAY"])])
    # federal "observed" days can fall on 24/31 Dec - keep the federal name
    return hol.drop_duplicates("DATE", keep="first").sort_values("DATE").reset_index(drop=True)


def event_table(start=2013, end=2026):
    ev = []
    for y in range(start, end + 1):
        if y != 2020:
            ev.append((_nth_weekday(y, 11, 6, 0), "NYC Marathon"))
        if y not in (2020, 2021):
            sp = pd.Timestamp(y, 3, 17)
            ev.append((sp - pd.Timedelta(days=1) if sp.weekday() == 6 else sp,
                       "St. Patrick's Day Parade"))
            ev.append((_nth_weekday(y, 6, 6, -1), "NYC Pride March"))
            ev.append((_nth_weekday(y, 6, 6, 1), "Puerto Rican Day Parade"))
            ev.append((_nth_weekday(y, 5, 6, 0), "Five Boro Bike Tour"))
        if y in UNGA_OPENING:
            o = pd.Timestamp(UNGA_OPENING[y])
            for k in range(5):
                ev.append((o + pd.Timedelta(days=k), "UN General Assembly week"))
    ev += [(pd.Timestamp("2014-02-02"), "Super Bowl XLVIII (MetLife)")]
    ev += [(pd.Timestamp("2021-08-29"), "Five Boro Bike Tour")]          # 2021 only: moved to August (COVID, then Tropical Storm Henri)
    ev += [(pd.Timestamp(d), "Pope Francis visit") for d in ("2015-09-24", "2015-09-25")]  # in NYC 24 Sep 5 pm - 26 Sep 8:40 am
    return pd.DataFrame(ev, columns=["DATE", "EVENT"]).drop_duplicates("DATE").sort_values("DATE")


def add_final_calendar(df):
    df = df.copy()
    hol, ev = holiday_table(), event_table()
    df = df.drop(columns=[c for c in ("HOLIDAY", "EVENT") if c in df.columns])
    df = df.merge(hol, on="DATE", how="left").merge(ev, on="DATE", how="left")
    df["HOLIDAY"] = df["HOLIDAY"].fillna("None")
    df["EVENT"] = df["EVENT"].fillna("None")
    df["DAY_NAME"] = pd.Categorical(df["DATE"].dt.day_name(), DAY_ORDER, ordered=True)
    df["IS_COVID"] = df["DATE"].between(COVID_START, COVID_END).astype(int)
    return df


def effect_vs_normal_days(daily, label_col, window_days=21):
    """
    Effect of a holiday / event on traffic, measured fairly:
    each special day is compared with ORDINARY days of the SAME facility, SAME weekday,
    within +/- 3 weeks (no holidays, no events, no COVID). Result: % difference.
    """
    base = daily[(daily["HOLIDAY"] == "None") & (daily["EVENT"] == "None") & (daily["IS_COVID"] == 0)]
    special = daily[(daily[label_col] != "None") & (daily["IS_COVID"] == 0)]
    by_key = {k: g.set_index("DATE")["TOTAL"] for k, g in base.groupby(["FAC_G2", "DAY_OF_WEEK"])}
    out = []
    for r in special.itertuples():
        s = by_key.get((r.FAC_G2, r.DAY_OF_WEEK))
        if s is None:
            continue
        w = s[(s.index >= r.DATE - pd.Timedelta(days=window_days)) &
              (s.index <= r.DATE + pd.Timedelta(days=window_days))]
        if len(w) >= 2:
            out.append((r.FAC_G2, getattr(r, label_col), r.DATE, r.TOTAL, w.mean()))
    res = pd.DataFrame(out, columns=["FAC_G2", label_col, "DATE", "VEHICLES", "NORMAL_DAY"])
    res["PCT_DIFF"] = (res["VEHICLES"] / res["NORMAL_DAY"] - 1) * 100
    return res


# ----------------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------------
def save_table(df, name, index=False):
    path = os.path.join(OUT, name)
    df.to_csv(path, index=index)
    print(f"  saved table  -> outputs/{name}")
    return path


def save_fig(fig, name, source="Source: Port Authority traffic data, Jan 2013 - May 2025; Group 2 analysis."):
    fig.text(0.01, 0.005, source, fontsize=7, color=GREY, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure -> outputs/{name}")
    return path


class KeyNumbers:
    """Collects the key numbers and ready-made sentences into outputs/KEY_NUMBERS.txt"""
    def __init__(self, title):
        self.lines = [title, "=" * len(title), ""]

    def add(self, text):
        self.lines.append(text)
        print("  " + text)

    def save(self, name="KEY_NUMBERS.txt"):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines))
        print(f"\nSaved outputs/{name}  <- open this file, it has every number you need")


def fmt_m(x):
    return f"{x / 1e6:,.1f} million"


def pct(x, d=1):
    return f"{x:+.{d}f}%"
