"""
P5_busiest_times.py  -  Goal 3: busiest times and what changes them  (Muhaimin Ul Zadid)
Answers: busiest year, season, month, week, day of week, hour (and hour x day),
busiest single days and hours, holiday effects and NYC event effects.
Run:  python P5_busiest_times.py      (about 1-3 minutes)
All charts and tables go into the "outputs" folder. Key sentences go into outputs/KEY_NUMBERS.txt
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from final_common import (load_daily, load_hourly, normal_period, effect_vs_normal_days, save_fig,
                          save_table, KeyNumbers, FAC_ORDER, FAC_NAME, FAC_COLOR, NAVY, GREY, RED,
                          DAY_ORDER, MONTH_NAME, LAST_FULL_YEAR, fmt_m)

k = KeyNumbers("GOAL 3 - BUSIEST TIMES: KEY NUMBERS (Zadid)")
d_all = load_daily(complete_only=False)   # totals and all-crossings series: every recorded day
d = load_daily()                          # per-crossing averages: closure days removed (see final_common)
h = load_hourly()
dn = normal_period(d)                     # typical patterns: COVID period removed
hn = normal_period(h)
system = d_all.groupby("DATE", as_index=False).agg(TOTAL=("TOTAL", "sum"), N_FAC=("FAC_G2", "nunique"))
system = system[system["N_FAC"] == system["N_FAC"].max()]   # only days with all facilities
system = system.merge(d_all.drop_duplicates("DATE")[["DATE", "YEAR", "MONTH", "WEEK_OF_YEAR", "DAY_NAME",
                                                 "SEASON", "HOLIDAY", "EVENT", "IS_COVID"]], on="DATE")
sys_n = system[system["IS_COVID"] == 0]

# ---------------------------------------------------------------- 1. BY YEAR
print("\n1. Year")
yr = d_all.groupby(["YEAR", "FAC_G2"])["TOTAL"].sum().unstack()[FAC_ORDER]
annual = d_all.groupby("YEAR")["TOTAL"].sum()
full = annual.loc[:LAST_FULL_YEAR]
save_table((yr / 1e6).round(2).assign(ALL=(yr.sum(axis=1) / 1e6).round(2)).reset_index(),
           "T1_vehicles_by_year_millions.csv")
fig, ax = plt.subplots(figsize=(10, 4.8))
bottom = np.zeros(len(full))
for f in FAC_ORDER:
    v = yr.loc[full.index, f].values / 1e6
    ax.bar(full.index, v, bottom=bottom, color=FAC_COLOR[f], label=FAC_NAME[f], width=0.75)
    bottom += v
for x, v in zip(full.index, full.values / 1e6):
    ax.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=8)
ax.set_title("Figure 4.1 - Vehicles per year at the six crossings (millions, eastbound)")
ax.set_ylabel("Millions of vehicles"); ax.set_xticks(full.index)
ax.legend(ncol=3, fontsize=8, loc="lower left"); ax.set_ylim(0, full.max() / 1e6 * 1.12)
save_fig(fig, "F4_1_vehicles_by_year.png")
k.add(f"Busiest full year: {full.idxmax()} with {fmt_m(full.max())} vehicles; quietest: {full.idxmin()} "
      f"({fmt_m(full.min())}, COVID). 2024: {fmt_m(full.loc[LAST_FULL_YEAR])}; "
      f"2019 (pre-COVID): {fmt_m(full.loc[2019])}. Change 2013->2024: "
      f"{(full.loc[LAST_FULL_YEAR] / full.loc[2013] - 1) * 100:+.1f}%.")
share24 = (yr.loc[LAST_FULL_YEAR] / yr.loc[LAST_FULL_YEAR].sum() * 100).round(1)
k.add("Share of 2024 traffic: " + ", ".join(f"{f} {share24[f]}%" for f in FAC_ORDER))

# ---------------------------------------------------------------- 2. MONTH + SEASON
print("\n2. Month and season")
m_sys = sys_n.groupby("MONTH")["TOTAL"].mean()
m_fac = dn.groupby(["MONTH", "FAC_G2"])["TOTAL"].mean().unstack()[FAC_ORDER]
m_idx = m_fac / m_fac.mean() * 100
save_table(m_fac.round(0).assign(ALL_FACILITIES=m_sys.round(0)).rename(index=MONTH_NAME).reset_index(),
           "T2_avg_vehicles_per_day_by_month.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
cols = [RED if m == m_sys.idxmax() else (GREY if m == m_sys.idxmin() else NAVY) for m in m_sys.index]
a1.bar([MONTH_NAME[m] for m in m_sys.index], m_sys.values / 1e3, color=cols)
a1.set_title("All six crossings: average vehicles per day")
a1.set_ylabel("Thousands of vehicles per day")
a1.set_ylim(m_sys.min() / 1e3 * 0.9, m_sys.max() / 1e3 * 1.04)
for f in FAC_ORDER:
    a2.plot([MONTH_NAME[m] for m in m_idx.index], m_idx[f], marker="o", ms=3, color=FAC_COLOR[f], label=f)
a2.axhline(100, color=GREY, lw=1, ls="--")
a2.set_title("Each crossing: month vs its own average (=100)"); a2.legend(fontsize=7, ncol=2)
fig.suptitle("Figure 4.2 - Seasonality: traffic by month (COVID period excluded)", fontweight="bold")
save_fig(fig, "F4_2_by_month.png")
busiest_m, quiet_m = m_sys.idxmax(), m_sys.idxmin()
k.add(f"Busiest month (system): {MONTH_NAME[busiest_m]} ({m_sys.max():,.0f} vehicles/day); quietest: "
      f"{MONTH_NAME[quiet_m]} ({m_sys.min():,.0f}/day) -> {(m_sys.max() / m_sys.min() - 1) * 100:.1f}% more "
      f"traffic in the busiest month.")
k.add("Busiest month by crossing: " + ", ".join(f"{f} {MONTH_NAME[m_fac[f].idxmax()]}" for f in FAC_ORDER))
s_sys = sys_n.groupby("SEASON")["TOTAL"].mean().reindex(["Winter", "Spring", "Summer", "Fall"])
save_table(s_sys.round(0).reset_index(), "T3_avg_vehicles_per_day_by_season.csv")
k.add("Average vehicles per day by season: " + ", ".join(f"{s} {v:,.0f}" for s, v in s_sys.items()))

# ---------------------------------------------------------------- 3. WEEK OF YEAR
print("\n3. Week of year")
w = sys_n[sys_n["WEEK_OF_YEAR"] <= 52].groupby("WEEK_OF_YEAR")["TOTAL"].mean()
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(w.index, w.values / 1e3, color=NAVY, marker="o", ms=3)
for wk, lab in [(w.idxmax(), "busiest"), (w.idxmin(), "quietest")]:
    ax.annotate(f"Week {wk} ({lab})", (wk, w[wk] / 1e3), textcoords="offset points", xytext=(0, 10),
                ha="center", fontsize=8, color=RED)
ax.set_ylim(w.min() / 1e3 * 0.97, w.max() / 1e3 * 1.04)
ax.set_title("Figure 4.3 - Average vehicles per day by week of the year (all crossings, COVID excluded)")
ax.set_xlabel("Week of the year (1 = first week of January)"); ax.set_ylabel("Thousands per day")
save_fig(fig, "F4_3_by_week_of_year.png")
save_table(w.round(0).reset_index(), "T4_avg_vehicles_per_day_by_week.csv")
k.add(f"Busiest week of the year: week {w.idxmax()} ({w.max():,.0f}/day); quietest: week {w.idxmin()} "
      f"({w.min():,.0f}/day).")

# ---------------------------------------------------------------- 4. DAY OF WEEK
print("\n4. Day of week")
dw_sys = sys_n.groupby("DAY_NAME", observed=True)["TOTAL"].mean().reindex(DAY_ORDER)
dw_fac = dn.groupby(["DAY_NAME", "FAC_G2"], observed=True)["TOTAL"].mean().unstack().reindex(DAY_ORDER)[FAC_ORDER]
dw_idx = dw_fac / dw_fac.mean() * 100
save_table(dw_fac.round(0).assign(ALL_FACILITIES=dw_sys.round(0)).reset_index(), "T5_avg_vehicles_by_weekday.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
cols = [RED if x == dw_sys.idxmax() else NAVY for x in dw_sys.index]
a1.bar([x[:3] for x in dw_sys.index], dw_sys.values / 1e3, color=cols)
a1.set_ylim(dw_sys.min() / 1e3 * 0.9, dw_sys.max() / 1e3 * 1.04)
a1.set_title("All crossings: average vehicles per day"); a1.set_ylabel("Thousands")
im = a2.imshow(dw_idx.T.values, cmap="RdYlBu_r", aspect="auto")
a2.set_xticks(range(7)); a2.set_xticklabels([x[:3] for x in DAY_ORDER])
a2.set_yticks(range(6)); a2.set_yticklabels(FAC_ORDER); a2.grid(False)
for i in range(6):
    for j in range(7):
        a2.text(j, i, f"{dw_idx.T.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
a2.set_title("Each crossing: weekday vs its own average (=100)")
fig.suptitle("Figure 4.4 - Busiest days of the week (COVID period excluded)", fontweight="bold")
save_fig(fig, "F4_4_by_weekday.png")
k.add(f"Busiest weekday (system): {dw_sys.idxmax()} ({dw_sys.max():,.0f}/day); quietest: {dw_sys.idxmin()} "
      f"({dw_sys.min():,.0f}/day).")
k.add("Busiest weekday by crossing: " + ", ".join(f"{f} {dw_fac[f].idxmax()}" for f in FAC_ORDER))

# ---------------------------------------------------------------- 5. HOUR + HOUR x DAY
print("\n5. Hour of day")
hn = hn.assign(DAYTYPE=np.where(hn["IS_WEEKEND"] == 1, "Weekend", "Weekday"))
days_per = hn.groupby(["DAYTYPE"])["DATE"].nunique()
hr = hn.groupby(["DAYTYPE", "HOUR"])["TOTAL"].sum().unstack(0).div(days_per)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
a1.plot(hr.index, hr["Weekday"] / 1e3, color=NAVY, marker="o", ms=3, label="Weekday")
a1.plot(hr.index, hr["Weekend"] / 1e3, color=RED, marker="o", ms=3, label="Weekend")
a1.set_xticks(range(0, 24, 2)); a1.set_xlabel("Hour starting"); a1.set_ylabel("Thousands of vehicles in the hour")
a1.set_title("All crossings: average vehicles per hour"); a1.legend()
hf = hn[hn["DAYTYPE"] == "Weekday"].groupby(["HOUR", "FAC_G2"])["TOTAL"].sum().unstack()[FAC_ORDER]
hf = hf / hf.sum() * 100
for f in FAC_ORDER:
    a2.plot(hf.index, hf[f], color=FAC_COLOR[f], label=f)
a2.set_xticks(range(0, 24, 2)); a2.set_xlabel("Hour starting"); a2.set_ylabel("% of the day's traffic")
a2.set_title("Each crossing on weekdays: share of daily traffic per hour"); a2.legend(fontsize=7, ncol=2)
fig.suptitle("Figure 4.5 - Busiest hours of the day (COVID period excluded)", fontweight="bold")
save_fig(fig, "F4_5_by_hour.png")
save_table(hr.round(0).reset_index(), "T6_avg_vehicles_by_hour_weekday_weekend.csv")
peak_wd, peak_we = hr["Weekday"].idxmax(), hr["Weekend"].idxmax()
k.add(f"Weekday peak hour: {peak_wd}:00-{peak_wd + 1}:00 ({hr['Weekday'].max():,.0f} vehicles/hour, "
      f"{hr['Weekday'].max() / hr['Weekday'].sum() * 100:.1f}% of the day). Weekend peak: {peak_we}:00 "
      f"({hr['Weekend'].max():,.0f}/hour). Quietest hour: {hr['Weekday'].idxmin()}:00.")
pk = hn[hn["DAYTYPE"] == "Weekday"].groupby(["FAC_G2", "HOUR"])["TOTAL"].sum().unstack(0).idxmax()
k.add("Weekday peak hour by crossing: " + ", ".join(f"{f} {pk[f]}:00" for f in FAC_ORDER))
am = hr.loc[6:9, "Weekday"].sum() / hr["Weekday"].sum() * 100
pm = hr.loc[16:19, "Weekday"].sum() / hr["Weekday"].sum() * 100
k.add(f"Weekday AM peak 6-10 am carries {am:.1f}% of daily traffic; PM peak 4-8 pm carries {pm:.1f}% "
      f"(note: tolls/counts are EASTBOUND only, i.e., into New York).")

hd = hn.groupby(["DAY_NAME", "HOUR"], observed=True)["TOTAL"].sum().unstack()
hd = hd.div(hn.groupby("DAY_NAME", observed=True)["DATE"].nunique(), axis=0).reindex(DAY_ORDER)
fig, ax = plt.subplots(figsize=(12, 3.9))
im = ax.imshow(hd.values / 1e3, cmap="YlOrRd", aspect="auto")
ax.set_yticks(range(7)); ax.set_yticklabels(DAY_ORDER); ax.set_xticks(range(24))
ax.set_xticklabels([f"{x}" for x in range(24)]); ax.grid(False); ax.set_xlabel("Hour starting")
cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("Thousands of vehicles per hour")
ax.set_title("Figure 4.6 - Heat map: average vehicles per hour by day and hour (all crossings, COVID excluded)")
save_fig(fig, "F4_6_heatmap_day_hour.png")
save_table(hd.round(0).reset_index(), "T7_heatmap_day_by_hour.csv")
top = hd.stack().sort_values(ascending=False).head(5)
k.add("Five busiest day-hours of the week: " + "; ".join(f"{dname} {hh}:00 ({v:,.0f})" for (dname, hh), v in top.items()))

# ---------------------------------------------------------------- 6. YEAR x MONTH heat map
ym = system.groupby(["YEAR", "MONTH"])["TOTAL"].mean().unstack()
fig, ax = plt.subplots(figsize=(11, 4.6))
im = ax.imshow(ym.values / 1e3, cmap="YlGnBu", aspect="auto")
ax.set_yticks(range(len(ym))); ax.set_yticklabels(ym.index); ax.set_xticks(range(12))
ax.set_xticklabels([MONTH_NAME[m] for m in ym.columns]); ax.grid(False)
for i in range(ym.shape[0]):
    for j in range(ym.shape[1]):
        if not np.isnan(ym.values[i, j]):
            ax.text(j, i, f"{ym.values[i, j] / 1e3:.0f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, pad=0.01).set_label("Thousands per day")
ax.set_title("Figure 4.7 - Average vehicles per day by year and month (all crossings)")
save_fig(fig, "F4_7_heatmap_year_month.png")
save_table(ym.round(0).reset_index(), "T8_avg_per_day_year_by_month.csv")

# ---------------------------------------------------------------- 7. BUSIEST DAYS AND HOURS
print("\n7. Busiest single days and hours")
top_days = system.nlargest(10, "TOTAL")[["DATE", "DAY_NAME", "TOTAL", "HOLIDAY", "EVENT"]]
top_days["DATE"] = top_days["DATE"].dt.strftime("%a %d %b %Y")
save_table(top_days, "T9_top10_busiest_days.csv")
quiet = system[system["IS_COVID"] == 0].nsmallest(10, "TOTAL")[["DATE", "DAY_NAME", "TOTAL", "HOLIDAY", "EVENT"]]
quiet = quiet.merge(d_all.drop_duplicates("DATE")[["DATE", "SNOW_MM", "PRECIP_MM"]], on="DATE")
quiet["DATE"] = quiet["DATE"].dt.strftime("%a %d %b %Y")
save_table(quiet, "T10_top10_quietest_days_non_covid.csv")
sys_h = load_hourly(valid_only=False).groupby(["DATE", "HOUR"])["TOTAL"].sum().nlargest(10).reset_index()
sys_h["DATE"] = sys_h["DATE"].dt.strftime("%a %d %b %Y")
save_table(sys_h, "T11_top10_busiest_hours.csv")
k.add(f"Busiest single day on record: {top_days.iloc[0]['DATE']} ({top_days.iloc[0]['TOTAL']:,.0f} vehicles). "
      f"Busiest single hour: {sys_h.iloc[0]['DATE']} at {sys_h.iloc[0]['HOUR']}:00 ({sys_h.iloc[0]['TOTAL']:,.0f}).")
k.add(f"Quietest non-COVID day: {quiet.iloc[0]['DATE']} ({quiet.iloc[0]['TOTAL']:,.0f}; snow {quiet.iloc[0]['SNOW_MM']} mm).")

# ---------------------------------------------------------------- 8. HOLIDAYS
print("\n8. Holidays (each holiday vs ordinary same-weekday days within 3 weeks)")
he = effect_vs_normal_days(d, "HOLIDAY")
hs = (he.groupby("HOLIDAY").apply(lambda g: (g["VEHICLES"].sum() / g["NORMAL_DAY"].sum() - 1) * 100)
      .sort_values())
hfac = he.groupby(["HOLIDAY", "FAC_G2"])["PCT_DIFF"].mean().unstack()[FAC_ORDER]
save_table(hfac.round(1).assign(ALL_FACILITIES=hs.round(1)).sort_values("ALL_FACILITIES").reset_index(),
           "T12_holiday_effect_pct.csv")
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(hs.index, hs.values, color=[RED if v < 0 else "#2E8B57" for v in hs.values])
for y, v in enumerate(hs.values):
    ax.text(v + (0.6 if v >= 0 else -0.6), y, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(hs.min() - 4, hs.max() + 4)
ax.set_title("Figure 4.8 - Holiday effect: traffic vs an ordinary day (same weekday, +/-3 weeks)")
ax.set_xlabel("% difference in vehicles (all crossings)")
save_fig(fig, "F4_8_holiday_effect.png")
k.add(f"Quietest holiday: {hs.index[0]} ({hs.iloc[0]:+.1f}%); 2nd: {hs.index[1]} ({hs.iloc[1]:+.1f}%). "
      f"Busiest holiday-related day: {hs.index[-1]} ({hs.iloc[-1]:+.1f}%).")

# ---------------------------------------------------------------- 9. NYC EVENTS
print("\n9. NYC events")
ee = effect_vs_normal_days(d, "EVENT")
es = ee.groupby("EVENT").apply(lambda g: (g["VEHICLES"].sum() / g["NORMAL_DAY"].sum() - 1) * 100).sort_values()
efac = ee.groupby(["EVENT", "FAC_G2"])["PCT_DIFF"].median().unstack().reindex(columns=FAC_ORDER)
save_table(efac.round(1).assign(ALL_FACILITIES=es.round(1)).sort_values("ALL_FACILITIES").reset_index(),
           "T13_nyc_event_effect_pct.csv")
fig, ax = plt.subplots(figsize=(11, 4.8))
x = np.arange(len(efac.index)); wdt = 0.13
order = es.index
for i, f in enumerate(FAC_ORDER):
    ax.bar(x + (i - 2.5) * wdt, efac.loc[order, f], wdt, color=FAC_COLOR[f], label=f)
ax.axhline(0, color="black", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(order, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("% vs ordinary day"); ax.legend(ncol=6, fontsize=7)
ax.set_title("Figure 4.9 - NYC events: traffic vs an ordinary day, by crossing")
save_fig(fig, "F4_9_event_effect.png")
for ev_name in es.index:
    row = efac.loc[ev_name]
    k.add(f"{ev_name}: all crossings {es[ev_name]:+.1f}%; biggest change at {row.abs().idxmax()} "
          f"({row[row.abs().idxmax()]:+.1f}%).")

# ---------------------------------------------------------------- 10. SUMMARY TABLE BY FACILITY
summary = pd.DataFrame({
    "Share of 2024 traffic (%)": share24,
    "Busiest month": [MONTH_NAME[m_fac[f].idxmax()] for f in FAC_ORDER],
    "Quietest month": [MONTH_NAME[m_fac[f].idxmin()] for f in FAC_ORDER],
    "Busiest weekday": [dw_fac[f].idxmax() for f in FAC_ORDER],
    "Weekday peak hour": [f"{pk[f]}:00" for f in FAC_ORDER],
    "Busiest holiday-type day": [hfac[f].idxmax() for f in FAC_ORDER],
    "Quietest holiday": [hfac[f].idxmin() for f in FAC_ORDER]}, index=FAC_ORDER)
save_table(summary.reset_index().rename(columns={"index": "Facility"}), "T14_busiest_times_summary_by_facility.csv")
k.save()
print("\nDONE. Results are in the outputs folder (start with KEY_NUMBERS.txt).")
