"""
P4_toll_violators.py  -  Goal 2 (toll violators) + violators part of Goal 3  (Adeniyi Olanrewaju Adenekan)
Answers: how many toll violators by year, month, week, day, hour and facility; how the rate
changed after cashless tolling; and how violations relate to busy and quiet times.
Run:  python P4_toll_violators.py      (about 1-2 minutes)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from final_common import (load_daily, load_hourly, save_fig, save_table, KeyNumbers, FAC_ORDER,
                          FAC_NAME, FAC_COLOR, NAVY, GREY, RED, DAY_ORDER, MONTH_NAME, LAST_FULL_YEAR, fmt_m)

# Cashless (all-electronic) tolling start dates - see PPR1 Section 3.4 for sources
CASHLESS = {"Bayonne": "2017-02-15", "Outerbridge": "2019-04-15", "Goethals": "2019-09-30",
            "Holland": "2020-12-23", "GWB": "2022-07-10", "Lincoln": "2022-12-11"}
# Illustrative toll used ONLY for a rough 'revenue at risk' figure. CHECK the current
# passenger-car E-ZPass peak toll on panynj.gov (Tolls page) and type it here before you run.
TOLL_FOR_ILLUSTRATION = 16.06

k = KeyNumbers("GOAL 2 - TOLL VIOLATORS: KEY NUMBERS (Adeniyi)")
d = load_daily(complete_only=False)       # counts: use every recorded day
h = load_hourly(valid_only=False)      # counts: every recorded hour


def table(df, keys):
    t = df.groupby(keys, observed=True).agg(VIOLATIONS=("VIOLATION", "sum"), VEHICLES=("TOTAL", "sum")).reset_index()
    t["RATE_PCT"] = (t["VIOLATIONS"] / t["VEHICLES"] * 100).round(2)
    return t


# ---------------------------------------------------------------- totals
tot_v, tot_n = d["VIOLATION"].sum(), d["TOTAL"].sum()
k.add(f"Total recorded toll violations Jan 2013 - May 2025: {tot_v:,.0f} of {tot_n:,.0f} vehicles "
      f"({tot_v / tot_n * 100:.2f}%).")

# ---------------------------------------------------------------- YEAR
y = table(d, ["YEAR"]); save_table(y, "T1_violations_by_year.csv")
yf = y[y["YEAR"] <= LAST_FULL_YEAR]
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.bar(yf["YEAR"], yf["VIOLATIONS"] / 1e6, color=NAVY)
ax2 = ax.twinx(); ax2.plot(yf["YEAR"], yf["RATE_PCT"], color=RED, marker="o"); ax2.grid(False)
ax2.set_ylabel("Violation rate (% of vehicles)", color=RED); ax.set_ylabel("Violations (millions)")
for x_, v in zip(yf["YEAR"], yf["RATE_PCT"]):
    ax2.text(x_, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8, color=RED)
ax.set_xticks(yf["YEAR"]); ax.set_title("Figure 3.1 - Toll violations per year: number (bars) and rate (line)")
save_fig(fig, "F3_1_violations_by_year.png")
pk = yf.loc[yf["RATE_PCT"].idxmax()]
r24 = yf[yf["YEAR"] == LAST_FULL_YEAR].iloc[0]
k.add(f"Peak year: {int(pk.YEAR)} with {pk.VIOLATIONS:,.0f} violations ({pk.RATE_PCT:.2f}%). "
      f"{LAST_FULL_YEAR}: {r24.VIOLATIONS:,.0f} ({r24.RATE_PCT:.2f}%). 2013: {yf.iloc[0].VIOLATIONS:,.0f} "
      f"({yf.iloc[0].RATE_PCT:.2f}%). Jan-May 2025: "
      f"{y[y['YEAR'] == 2025]['VIOLATIONS'].sum():,.0f} ({y[y['YEAR'] == 2025]['RATE_PCT'].sum():.2f}%).")
k.add(f"Average per day in {LAST_FULL_YEAR}: {r24.VIOLATIONS / 366:,.0f} violations a day.")

# ---------------------------------------------------------------- MONTH (year x month heat map)
m = table(d, ["YEAR", "MONTH"]); save_table(m, "T2_violations_by_year_month.csv")
mp = m.pivot(index="YEAR", columns="MONTH", values="RATE_PCT")
fig, ax = plt.subplots(figsize=(11, 4.8))
im = ax.imshow(mp.values, cmap="Reds", aspect="auto")
ax.set_yticks(range(len(mp))); ax.set_yticklabels(mp.index); ax.set_xticks(range(12))
ax.set_xticklabels([MONTH_NAME[c] for c in mp.columns]); ax.grid(False)
for i in range(mp.shape[0]):
    for j in range(mp.shape[1]):
        if not np.isnan(mp.values[i, j]):
            ax.text(j, i, f"{mp.values[i, j]:.1f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, pad=0.01).set_label("% of vehicles")
ax.set_title("Figure 3.2 - Toll violation rate (%) by year and month")
save_fig(fig, "F3_2_violation_rate_year_month.png")
top_m = m.nlargest(10, "VIOLATIONS")
k.add("Ten months with the most violations: " + "; ".join(
    f"{MONTH_NAME[int(r.MONTH)]} {int(r.YEAR)} ({r.VIOLATIONS:,.0f}, {r.RATE_PCT:.1f}%)" for r in top_m.itertuples()))
mm = table(d[d["YEAR"] <= LAST_FULL_YEAR], ["MONTH"])
save_table(mm.assign(MONTH=mm["MONTH"].map(MONTH_NAME)), "T3_violations_by_calendar_month.csv")
k.add(f"Across all years the month with the most violations is {MONTH_NAME[int(mm.loc[mm['VIOLATIONS'].idxmax(), 'MONTH'])]} "
      f"and the highest rate is in {MONTH_NAME[int(mm.loc[mm['RATE_PCT'].idxmax(), 'MONTH'])]}.")

# ---------------------------------------------------------------- WEEK
d["ISO_YEAR"] = d["DATE"].dt.isocalendar().year.astype(int)
wk = table(d, ["ISO_YEAR", "WEEK_OF_YEAR"]); save_table(wk, "T4_violations_by_week.csv")
wk["WEEK_START"] = pd.to_datetime(wk["ISO_YEAR"].astype(str) + wk["WEEK_OF_YEAR"].astype(str).str.zfill(2) + "1",
                                  format="%G%V%u")
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(wk["WEEK_START"], wk["VIOLATIONS"] / 1e3, color=NAVY, lw=0.8)
ax.set_ylabel("Violations per week (thousands)")
ax.set_title("Figure 3.3 - Toll violations per week, 2013 - May 2025")
save_fig(fig, "F3_3_violations_by_week.png")
k.add(f"Average violations per week: {wk['VIOLATIONS'].mean():,.0f} (2024: "
      f"{wk[wk['ISO_YEAR'] == LAST_FULL_YEAR]['VIOLATIONS'].mean():,.0f}). Highest week: week "
      f"{int(wk.loc[wk['VIOLATIONS'].idxmax(), 'WEEK_OF_YEAR'])} of {int(wk.loc[wk['VIOLATIONS'].idxmax(), 'ISO_YEAR'])} "
      f"({wk['VIOLATIONS'].max():,.0f}).")

# ---------------------------------------------------------------- FACILITY + FACILITY x YEAR
f = table(d, ["FAC_G2"]).set_index("FAC_G2").loc[FAC_ORDER].reset_index()
save_table(f, "T5_violations_by_facility.csv")
g = table(d, ["FAC_G"]); save_table(g, "T6_violations_by_facility_group.csv")
fy = table(d, ["FAC_G2", "YEAR"]); save_table(fy, "T7_violations_by_facility_year.csv")
fyp = fy.pivot(index="YEAR", columns="FAC_G2", values="RATE_PCT")[FAC_ORDER]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
a1.barh([FAC_NAME[x] for x in f["FAC_G2"]][::-1], (f["VIOLATIONS"] / 1e6)[::-1],
        color=[FAC_COLOR[x] for x in f["FAC_G2"]][::-1])
for i, (v, r) in enumerate(zip((f["VIOLATIONS"] / 1e6)[::-1], f["RATE_PCT"][::-1])):
    a1.text(v, i, f" {v:.1f}M ({r:.1f}%)", va="center", fontsize=8)
a1.set_xlabel("Violations 2013 - May 2025 (millions)"); a1.set_title("Total and rate by crossing")
for c in FAC_ORDER:
    a2.plot(fyp.index[fyp.index <= LAST_FULL_YEAR], fyp.loc[:LAST_FULL_YEAR, c], marker="o", ms=3,
            color=FAC_COLOR[c], label=c)
a2.set_ylabel("Violation rate (%)"); a2.set_title("Rate by crossing and year"); a2.legend(fontsize=7, ncol=2)
fig.suptitle("Figure 3.4 - Toll violations by facility", fontweight="bold")
save_fig(fig, "F3_4_violations_by_facility.png")
k.add("By crossing (total, rate): " + "; ".join(f"{r.FAC_G2} {r.VIOLATIONS / 1e6:.1f}M ({r.RATE_PCT:.2f}%)" for r in f.itertuples()))
k.add("By group: " + "; ".join(f"{r.FAC_G} {r.VIOLATIONS / 1e6:.1f}M ({r.RATE_PCT:.2f}%)" for r in g.itertuples()))
last = fy[fy["YEAR"] == LAST_FULL_YEAR].set_index("FAC_G2")["RATE_PCT"]
k.add(f"{LAST_FULL_YEAR} rate by crossing: " + ", ".join(f"{c} {last[c]:.2f}%" for c in FAC_ORDER))

# ---------------------------------------------------------------- BEFORE / AFTER CASHLESS
rows = []
for fac, day in CASHLESS.items():
    x = d[d["FAC_G2"] == fac]; day = pd.Timestamp(day)
    b = x[(x["DATE"] < day) & (x["DATE"] >= day - pd.DateOffset(years=1))]
    a = x[(x["DATE"] >= day) & (x["DATE"] < day + pd.DateOffset(years=1))]
    a2_ = x[(x["DATE"] >= day + pd.DateOffset(years=1)) & (x["DATE"] < day + pd.DateOffset(years=2))]
    rate = lambda z: z["VIOLATION"].sum() / z["TOTAL"].sum() * 100 if len(z) else np.nan
    rows.append((fac, day.date(), rate(b), rate(a), rate(a2_)))
cl = pd.DataFrame(rows, columns=["FACILITY", "CASHLESS_START", "RATE_YEAR_BEFORE", "RATE_FIRST_YEAR_AFTER",
                                 "RATE_SECOND_YEAR_AFTER"]).round(2)
save_table(cl, "T8_rate_before_after_cashless.csv")
for r in cl.itertuples():
    k.add(f"{r.FACILITY}: cashless from {r.CASHLESS_START}; rate {r.RATE_YEAR_BEFORE:.2f}% the year before -> "
          f"{r.RATE_FIRST_YEAR_AFTER:.2f}% first year after -> {r.RATE_SECOND_YEAR_AFTER:.2f}% second year.")

# ---------------------------------------------------------------- WEEKDAY + HOUR
wd = table(d, ["DAY_NAME"]).set_index("DAY_NAME").reindex(DAY_ORDER).reset_index()
save_table(wd, "T9_violations_by_weekday.csv")
hr = table(h, ["HOUR"]); save_table(hr, "T10_violations_by_hour.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
a1.bar([x[:3] for x in wd["DAY_NAME"]], wd["VIOLATIONS"] / 1e6, color=NAVY)
a1b = a1.twinx(); a1b.plot([x[:3] for x in wd["DAY_NAME"]], wd["RATE_PCT"], color=RED, marker="o"); a1b.grid(False)
a1.set_ylabel("Violations (millions)"); a1b.set_ylabel("Rate (%)", color=RED); a1.set_title("By day of week")
a2.bar(hr["HOUR"], hr["VIOLATIONS"] / 1e6, color=NAVY)
a2b = a2.twinx(); a2b.plot(hr["HOUR"], hr["RATE_PCT"], color=RED, marker="o", ms=3); a2b.grid(False)
a2.set_xlabel("Hour starting"); a2.set_ylabel("Violations (millions)"); a2b.set_ylabel("Rate (%)", color=RED)
a2.set_title("By hour of day"); a2.set_xticks(range(0, 24, 2))
fig.suptitle("Figure 3.5 - Toll violations by day of week and hour: number (bars) and rate (line)", fontweight="bold")
save_fig(fig, "F3_5_violations_weekday_hour.png")
k.add(f"Most violations on {wd.loc[wd['VIOLATIONS'].idxmax(), 'DAY_NAME']} ({wd['VIOLATIONS'].max():,.0f}); highest rate on "
      f"{wd.loc[wd['RATE_PCT'].idxmax(), 'DAY_NAME']} ({wd['RATE_PCT'].max():.2f}%).")
k.add(f"Most violations in the {int(hr.loc[hr['VIOLATIONS'].idxmax(), 'HOUR'])}:00 hour ({hr['VIOLATIONS'].max():,.0f}); "
      f"highest rate at {int(hr.loc[hr['RATE_PCT'].idxmax(), 'HOUR'])}:00 ({hr['RATE_PCT'].max():.2f}%).")

# ---------------------------------------------------------------- GOAL 3 LINK: busy vs quiet hours
hh = h[h["TOTAL"] > 0].copy()
hh["BUSY_BAND"] = hh.groupby("FAC_G2")["TOTAL"].transform(
    lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Quietest 25%", "Quiet-mid 25%", "Busy-mid 25%", "Busiest 25%"]))
band = table(hh, ["BUSY_BAND"]); save_table(band, "T11_violations_by_busy_band.csv")
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(band["BUSY_BAND"].astype(str), band["RATE_PCT"], color=[GREY, GREY, NAVY, RED])
for i, (v, n) in enumerate(zip(band["RATE_PCT"], band["VIOLATIONS"] / 1e6)):
    ax.text(i, v + 0.1, f"{v:.2f}%\n({n:.1f}M)", ha="center", fontsize=8)
ax.set_ylabel("Violation rate (%)"); ax.set_ylim(0, band["RATE_PCT"].max() * 1.2)
ax.set_title("Figure 4.13 - Violation rate in quiet vs busy hours (hours ranked within each crossing)")
save_fig(fig, "F4_13_violations_busy_vs_quiet.png")
k.add("Rate by traffic level of the hour: " + "; ".join(f"{r.BUSY_BAND} {r.RATE_PCT:.2f}% "
                                                         f"({r.VIOLATIONS / 1e6:.1f}M)" for r in band.itertuples()))
corr = d.groupby("DATE")[["TOTAL", "VIOLATION"]].sum().corr().iloc[0, 1]
k.add(f"Correlation between daily traffic and daily violations: {corr:.2f}.")

# ---------------------------------------------------------------- illustrative revenue at risk
v24 = r24.VIOLATIONS
k.add(f"ILLUSTRATIVE ONLY: {v24:,.0f} violations in {LAST_FULL_YEAR} x ${TOLL_FOR_ILLUSTRATION:.2f} = "
      f"${v24 * TOLL_FOR_ILLUSTRATION / 1e6:,.1f} million of tolls at risk if none were later collected "
      f"(2025 E-ZPass peak car toll; the data does not show how many violations were later collected; trucks and Tolls-by-Mail pay more).")
k.save()
print("\nDONE. Results are in the outputs folder (start with KEY_NUMBERS.txt).")
