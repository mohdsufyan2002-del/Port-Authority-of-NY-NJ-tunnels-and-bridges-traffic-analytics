"""
P2b_vehicle_type_and_speed.py  -  Goal 3 "type of car" + speeds through the year  (Jaswanth Prasad Vemulapalli)
Answers: how cars, trucks and buses differ by year, crossing, weekday and hour; and how average
speeds change by month, direction and crossing (and how speed relates to traffic and weather).
Run:  python P2b_vehicle_type_and_speed.py      (about 1-2 minutes)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from final_common import (load_daily, load_hourly, normal_period, _find, save_fig, save_table, KeyNumbers,
                          FAC_ORDER, FAC_NAME, FAC_COLOR, NAVY, GREY, RED, DAY_ORDER, MONTH_NAME, LAST_FULL_YEAR)

TYPES = {"Autos": "Cars", "Small_T": "Small trucks", "Large_T": "Large trucks", "Buses": "Buses"}
TCOL = {"Autos": NAVY, "Small_T": "#ED7D31", "Large_T": RED, "Buses": "#2E8B57"}
k = KeyNumbers("GOAL 3 - VEHICLE TYPE AND SPEEDS: KEY NUMBERS (Jaswanth)")
d_all = load_daily(complete_only=False)
d = load_daily()
h = normal_period(load_hourly())
dn = normal_period(d)

# ---------------------------------------------------------------- 1. mix by year
mix = d_all.groupby("YEAR")[list(TYPES)].sum()
mix_pct = mix.div(mix.sum(axis=1), axis=0) * 100
save_table(mix.round(0).join(mix_pct.round(2), rsuffix="_PCT").reset_index(), "T1_vehicle_type_by_year.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
yrs = mix.index[mix.index <= LAST_FULL_YEAR]
for t in ["Small_T", "Large_T", "Buses"]:
    a1.plot(yrs, mix.loc[yrs, t] / 1e6, marker="o", ms=3, color=TCOL[t], label=TYPES[t])
a1.set_ylabel("Millions per year"); a1.set_title("Trucks and buses per year"); a1.legend(fontsize=8)
a1.set_xticks(yrs); a1.tick_params(axis="x", rotation=45)
fm = d_all[d_all["YEAR"] == LAST_FULL_YEAR].groupby("FAC_G2")[list(TYPES)].sum().reindex(FAC_ORDER)
fm = fm.div(fm.sum(axis=1), axis=0) * 100
left = np.zeros(len(fm))
for t in TYPES:
    a2.barh(FAC_ORDER, fm[t], left=left, color=TCOL[t], label=TYPES[t]); left += fm[t].values
for i, f in enumerate(FAC_ORDER):
    a2.text(101, i, f"trucks {fm.loc[f, 'Small_T'] + fm.loc[f, 'Large_T']:.1f}%", va="center", fontsize=8)
a2.set_xlim(0, 125); a2.set_xlabel("% of vehicles"); a2.set_title(f"Vehicle mix by crossing, {LAST_FULL_YEAR}")
a2.legend(fontsize=7, loc="lower right"); a2.invert_yaxis()
fig.suptitle("Figure 4.10 - Type of vehicle: trend and mix by crossing", fontweight="bold")
save_fig(fig, "F4_10_vehicle_type_trend_mix.png")
r = mix_pct.loc[LAST_FULL_YEAR]
k.add(f"{LAST_FULL_YEAR} mix: cars {r['Autos']:.1f}%, small trucks {r['Small_T']:.1f}%, large trucks {r['Large_T']:.1f}%, "
      f"buses {r['Buses']:.1f}%.")
k.add(f"Trucks (small+large) {LAST_FULL_YEAR}: {(mix.loc[LAST_FULL_YEAR, 'Small_T'] + mix.loc[LAST_FULL_YEAR, 'Large_T']) / 1e6:.2f}M vs 2013: "
      f"{(mix.loc[2013, 'Small_T'] + mix.loc[2013, 'Large_T']) / 1e6:.2f}M. Buses {LAST_FULL_YEAR}: {mix.loc[LAST_FULL_YEAR, 'Buses'] / 1e6:.2f}M "
      f"vs 2019: {mix.loc[2019, 'Buses'] / 1e6:.2f}M.")
k.add("Truck share by crossing " + str(LAST_FULL_YEAR) + ": " +
      ", ".join(f"{f} {fm.loc[f, 'Small_T'] + fm.loc[f, 'Large_T']:.1f}%" for f in FAC_ORDER) +
      "; bus share: " + ", ".join(f"{f} {fm.loc[f, 'Buses']:.1f}%" for f in FAC_ORDER))
covid = d_all[(d_all["YEAR"] == 2020)][list(TYPES)].sum() / d_all[(d_all["YEAR"] == 2019)][list(TYPES)].sum() * 100 - 100
k.add("2020 vs 2019 by type: " + ", ".join(f"{TYPES[t]} {covid[t]:+.1f}%" for t in TYPES) +
      " (trucks kept moving during COVID; buses collapsed).")

# ---------------------------------------------------------------- 2. weekday + hour by type
wd = dn.groupby("DAY_NAME", observed=True)[list(TYPES)].mean().reindex(DAY_ORDER)
wd_idx = wd / wd.mean() * 100
h = h.assign(DAYTYPE=np.where(h["IS_WEEKEND"] == 1, "Weekend", "Weekday"))
hw = h[h["DAYTYPE"] == "Weekday"].groupby("HOUR")[list(TYPES)].sum()
hw_pct = hw / hw.sum() * 100
save_table(wd.round(0).reset_index(), "T2_vehicle_type_by_weekday.csv")
save_table(hw_pct.round(2).reset_index(), "T3_vehicle_type_by_hour_weekday_pct.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
for t in TYPES:
    a1.plot([x[:3] for x in DAY_ORDER], wd_idx[t], marker="o", color=TCOL[t], label=TYPES[t])
a1.axhline(100, color=GREY, ls="--", lw=1); a1.set_title("By day of week (each type: its own average = 100)")
a1.legend(fontsize=8)
for t in TYPES:
    a2.plot(hw_pct.index, hw_pct[t], color=TCOL[t], label=TYPES[t])
a2.set_xticks(range(0, 24, 2)); a2.set_xlabel("Hour starting"); a2.set_ylabel("% of the type's weekday traffic")
a2.set_title("By hour on weekdays")
fig.suptitle("Figure 4.11 - When each type of vehicle travels (COVID period excluded)", fontweight="bold")
save_fig(fig, "F4_11_vehicle_type_week_hour.png")
for t in TYPES:
    k.add(f"{TYPES[t]}: busiest weekday {wd[t].idxmax()}, quietest {wd[t].idxmin()} "
          f"({(wd[t].min() / wd[t].max() - 1) * 100:+.0f}%); weekday peak hour {hw_pct[t].idxmax()}:00.")
mon = dn.groupby("MONTH")[list(TYPES)].mean()
k.add("Busiest month by type: " + ", ".join(f"{TYPES[t]} {MONTH_NAME[mon[t].idxmax()]}" for t in TYPES))

# ---------------------------------------------------------------- 3. SPEEDS
sp = pd.read_csv(_find("Facility_Mobility_Speeds.txt"), sep="\t")
code = {"GWB": "GWB", "LT": "Lincoln", "HT": "Holland", "GB": "Goethals", "OBX": "Outerbridge", "BB": "Bayonne"}
sp["FAC_G2"] = sp["Facility"].map(code)
sp["MONTH_START"] = pd.to_datetime(sp["Month_Year"]).dt.to_period("M").dt.to_timestamp()
# PPR1 Section 3.4: in Dec 2024 Avg_Speed was overwritten with Freeflow at every crossing -> drop that month
sp = sp[sp["MONTH_START"] != "2024-12-01"]
sp["SPEED_GAP"] = sp["Avg_Speed"] - sp["Freeflow"]
save_table(sp[["FAC_G2", "Direction", "MONTH_START", "Freeflow", "Avg_Speed", "SPEED_GAP"]], "T4_speeds_clean.csv")
avg = sp.groupby(["FAC_G2", "Direction"])[["Freeflow", "Avg_Speed"]].mean().unstack()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1, 1.4]})
x = np.arange(len(FAC_ORDER))
a1.bar(x - 0.2, avg.loc[FAC_ORDER, ("Avg_Speed", "EB")], 0.4, color=NAVY, label="Eastbound (into NY)")
a1.bar(x + 0.2, avg.loc[FAC_ORDER, ("Avg_Speed", "WB")], 0.4, color=GREY, label="Westbound")
a1.scatter(x, avg.loc[FAC_ORDER, ("Freeflow", "EB")], marker="_", s=400, color=RED, label="Speed limit avg (free-flow)")
a1.set_xticks(x); a1.set_xticklabels(FAC_ORDER, fontsize=8); a1.set_ylabel("mph"); a1.legend(fontsize=7)
a1.set_title("Average speed, Jan 2024 - Apr 2025")
for f in FAC_ORDER:
    s = sp[(sp["FAC_G2"] == f) & (sp["Direction"] == "EB")].sort_values("MONTH_START")
    a2.plot(s["MONTH_START"], s["Avg_Speed"], marker="o", ms=3, color=FAC_COLOR[f], label=f)
a2.set_ylabel("mph"); a2.set_title("Eastbound average speed by month"); a2.legend(fontsize=7, ncol=2)
a2.tick_params(axis="x", rotation=45, labelsize=7)
fig.suptitle("Figure 4.12 - Speeds at the six crossings", fontweight="bold")
save_fig(fig, "F4_12_speeds.png", "Source: Port Authority Facility Mobility Speeds (monthly), Jan 2024 - Apr 2025; Dec 2024 removed (data error).")
for f in FAC_ORDER:
    k.add(f"{f}: EB {avg.loc[f, ('Avg_Speed', 'EB')]:.1f} mph, WB {avg.loc[f, ('Avg_Speed', 'WB')]:.1f} mph, "
          f"free-flow {avg.loc[f, ('Freeflow', 'EB')]:.1f} mph.")
s24 = sp[sp["MONTH_START"].dt.year == 2024].copy()
s24["SEASON"] = s24["MONTH_START"].dt.month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
                                                  5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer"}).fillna("Fall")
seas = s24.groupby(["FAC_G2", "SEASON"])["Avg_Speed"].mean().unstack()[["Winter", "Spring", "Summer", "Fall"]].reindex(FAC_ORDER)
save_table(seas.round(1).reset_index(), "T5_speed_by_season_2024.csv")
k.add("2024 speed by season (both directions): " + "; ".join(
    f"{f} slowest in {seas.loc[f].idxmin()} ({seas.loc[f].min():.1f}) / fastest in {seas.loc[f].idxmax()} ({seas.loc[f].max():.1f})"
    for f in FAC_ORDER))
# speed vs traffic volume and rain (monthly, 16 months - indicative only)
mv = d.assign(MONTH_START=d["DATE"].dt.to_period("M").dt.to_timestamp()).groupby(["FAC_G2", "MONTH_START"]).agg(
    VEH_PER_DAY=("TOTAL", "mean"), RAIN_MM=("PRECIP_MM", "sum"), SNOW_MM=("SNOW_MM", "sum")).reset_index()
j = sp.groupby(["FAC_G2", "MONTH_START"])["Avg_Speed"].mean().reset_index().merge(mv, on=["FAC_G2", "MONTH_START"])
cors = j.groupby("FAC_G2").apply(lambda g: pd.Series({"corr_speed_traffic": g["Avg_Speed"].corr(g["VEH_PER_DAY"]),
                                                      "corr_speed_rain": g["Avg_Speed"].corr(g["RAIN_MM"])})).reindex(FAC_ORDER)
save_table(cors.round(2).reset_index(), "T6_speed_correlations_monthly.csv")
k.add("Monthly correlation speed vs traffic (negative = busier months are slower): " +
      ", ".join(f"{f} {cors.loc[f, 'corr_speed_traffic']:.2f}" for f in FAC_ORDER) + " (only 16 months - indicative).")
k.save()
print("\nDONE. Results are in the outputs folder (start with KEY_NUMBERS.txt).")
