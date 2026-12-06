"""
P3_factors_and_congestion.py  -  Goal 1 (top five factors) + Goal 4 (congestion pricing)  (Subhechha Khatri)
Part A: turns the Model 2 top-five factors into plain numbers ("how much does each factor move traffic?")
        and measures weather effects.
Part B: congestion pricing (started 5 Jan 2025): our data (Jan-May), official Port Authority full-year
        2025 counts, time of day, vehicle type, speeds and Bus Terminal passengers.
Run:  python P3_factors_and_congestion.py      (about 1-2 minutes)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from final_common import (load_daily, load_hourly, normal_period, _find, save_fig, save_table, KeyNumbers,
                          FAC_ORDER, FAC_NAME, FAC_COLOR, NAVY, GREY, RED, DAY_ORDER, MONTH_NAME,
                          COVID_START, CONGESTION_PRICING_START, HERE, fmt_m)

k = KeyNumbers("GOAL 1 + GOAL 4 - FACTORS AND CONGESTION PRICING: KEY NUMBERS (Subhechha)")
d_all = load_daily(complete_only=False)
d = load_daily()
h = load_hourly()

# =============================================================================================
# PART A - GOAL 1: how big is each of the top five factors?
# =============================================================================================
print("\nPART A - Goal 1")
vi_path = os.path.join(HERE, "model2_varimp.csv")                  # H2O Flow numbers (preferred)
py_path = os.path.join(HERE, "python_variable_importance.csv")     # PPR2 Python rebuild (backup)
vi = None
if os.path.exists(vi_path):
    vi = pd.read_csv(vi_path); vi.columns = [c.lower() for c in vi.columns]; src_note = "H2O AutoML GBM"
elif os.path.exists(py_path):
    vi = pd.read_csv(py_path); vi.columns = ["variable", "percentage"]; src_note = "Python rebuild of the GBM"
if vi is not None:
    vi = vi.sort_values("percentage", ascending=False).head(10)
    vi["pct"] = vi["percentage"] * (100 if vi["percentage"].max() <= 1 else 1)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    cols = [NAVY if i < 5 else GREY for i in range(len(vi))]
    ax.barh(vi["variable"][::-1], vi["pct"][::-1], color=cols[::-1])
    for i, v in enumerate(vi["pct"][::-1]):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Share of the model's total importance (%)")
    ax.set_title("Figure 2.1 - What drives daily traffic: top 10 inputs of the winning model (top 5 in blue)")
    save_fig(fig, "F2_1_model2_variable_importance.png", f"Source: Group 2 Model 2 ({src_note}), PPR2.")
    save_table(vi[["variable", "pct"]].round(2), "T0_model2_importance_top10.csv")
else:
    print("  (model2_varimp.csv / python_variable_importance.csv not found - skipping Figure 2.1.)")

dn = normal_period(d)
sysd = d_all.groupby("DATE").agg(TOTAL=("TOTAL", "sum"), NF=("FAC_G2", "nunique")).reset_index()
sysd = sysd[sysd["NF"] == sysd["NF"].max()].merge(
    d_all.drop_duplicates("DATE")[["DATE", "YEAR", "MONTH", "WEEK_OF_YEAR", "DAY_NAME", "IS_COVID"]], on="DATE")
rows = []
# 1 YEAR (long-term level)
ann = d_all.groupby("YEAR")["TOTAL"].sum()
rows.append(("1. Year (long-term level)", "Lowest full year vs highest full year",
             f"{ann.loc[:2024].idxmin()}: {fmt_m(ann.loc[:2024].min())} vs {ann.loc[:2024].idxmax()}: {fmt_m(ann.loc[:2024].max())}",
             (ann.loc[:2024].min() / ann.loc[:2024].max() - 1) * 100))
# 2 FACILITY
fac = dn.groupby("FAC_G2")["TOTAL"].mean().reindex(FAC_ORDER)
rows.append(("2. Facility (which crossing)", "Busiest vs smallest crossing, vehicles per day",
             f"GWB {fac['GWB']:,.0f}/day vs Bayonne {fac['Bayonne']:,.0f}/day",
             (fac["Bayonne"] / fac["GWB"] - 1) * 100))
# 3 COVID
cv = sysd[(sysd["DATE"] >= COVID_START) & (sysd["DATE"] <= "2020-12-31")]
pre = sysd[(sysd["DATE"] >= COVID_START - pd.DateOffset(years=1)) & (sysd["DATE"] <= "2019-12-31")]
rows.append(("3. COVID period", "Avg per day 16 Mar-31 Dec 2020 vs same dates 2019",
             f"{cv['TOTAL'].mean():,.0f} vs {pre['TOTAL'].mean():,.0f}", (cv["TOTAL"].mean() / pre["TOTAL"].mean() - 1) * 100))
aprl = sysd[(sysd["YEAR"] == 2020) & (sysd["MONTH"] == 4)]["TOTAL"].mean()
apr19 = sysd[(sysd["YEAR"] == 2019) & (sysd["MONTH"] == 4)]["TOTAL"].mean()
# 4 WEEK OF YEAR
sn = sysd[sysd["IS_COVID"] == 0]
wk = sn[sn["WEEK_OF_YEAR"] <= 52].groupby("WEEK_OF_YEAR")["TOTAL"].mean()
rows.append(("4. Week of the year (seasonality)", "Quietest vs busiest week, vehicles per day",
             f"week {wk.idxmin()}: {wk.min():,.0f} vs week {wk.idxmax()}: {wk.max():,.0f}", (wk.min() / wk.max() - 1) * 100))
# 5 DAY OF WEEK
dw = sn.groupby("DAY_NAME", observed=True)["TOTAL"].mean()
rows.append(("5. Day of the week", "Quietest vs busiest weekday, vehicles per day",
             f"{dw.idxmin()}: {dw.min():,.0f} vs {dw.idxmax()}: {dw.max():,.0f}", (dw.min() / dw.max() - 1) * 100))
ft = pd.DataFrame(rows, columns=["Factor", "Comparison", "Values", "Size of effect (%)"]).round(1)
save_table(ft, "T1_top5_factors_size_of_effect.csv")
for r in ft.itertuples():
    k.add(f"{r.Factor}: {r.Comparison}: {r.Values} -> {r._4:+.1f}%")
k.add(f"Worst COVID month: April 2020 averaged {aprl:,.0f} vehicles/day vs {apr19:,.0f} in April 2019 "
      f"({(aprl / apr19 - 1) * 100:+.1f}%).")

# Weather: compare with DRY days of the same facility, same month, same weekday-type, same year
print("\n  Weather effect")
x = dn.copy()
x["WEATHER"] = np.select([x["IS_HEAVY_SNOW"] == 1, x["SNOW_MM"] > 0, x["IS_HEAVY_RAIN"] == 1, x["PRECIP_MM"] > 0,
                          x["IS_HOT"] == 1, x["IS_FREEZING"] == 1],
                         ["Heavy snow (50 mm+)", "Light snow", "Heavy rain (10 mm+)", "Light rain",
                          "Hot dry day (32C+)", "Freezing dry day"], "Dry")
x["KEY"] = x["FAC_G2"] + "_" + x["YEAR"].astype(str) + "_" + x["MONTH"].astype(str) + "_" + x["IS_WEEKEND"].astype(str)
dry = x[x["WEATHER"] == "Dry"].groupby("KEY")["TOTAL"].mean()
x["DRY_BASE"] = x["KEY"].map(dry)
xw = x.dropna(subset=["DRY_BASE"])
we = xw.groupby("WEATHER").apply(lambda g: pd.Series({"DAYS": g["DATE"].nunique(),
                                                      "PCT_VS_DRY": (g["TOTAL"].sum() / g["DRY_BASE"].sum() - 1) * 100}))
we = we.drop("Dry").sort_values("PCT_VS_DRY")
save_table(we.round(1).reset_index(), "T2_weather_effect_vs_dry_days.csv")
wf = xw[xw["WEATHER"] == "Heavy snow (50 mm+)"].groupby("FAC_G2").apply(
    lambda g: (g["TOTAL"].sum() / g["DRY_BASE"].sum() - 1) * 100).reindex(FAC_ORDER)
fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(we.index, we["PCT_VS_DRY"], color=[RED if v < 0 else "#2E8B57" for v in we["PCT_VS_DRY"]])
for i, v in enumerate(we["PCT_VS_DRY"]):
    ax.text(v - 0.5 if v < 0 else v + 0.5, i, f"{v:+.1f}%", va="center", ha="right" if v < 0 else "left", fontsize=8)
ax.axvline(0, color="black", lw=0.8); ax.set_xlim(min(we["PCT_VS_DRY"].min() * 1.25, -5), max(we["PCT_VS_DRY"].max() * 1.5, 3))
ax.set_xlabel("% difference vs a dry day (same crossing, month and day type)")
ax.set_title("Figure 2.2 - Weather effect on daily traffic (all crossings)")
save_fig(fig, "F2_2_weather_effect.png", "Source: Port Authority traffic + NOAA Central Park weather, 2013 - May 2025 (COVID excluded).")
k.add("Weather vs dry days: " + "; ".join(f"{i} {r.PCT_VS_DRY:+.1f}% ({int(r.DAYS)} days)" for i, r in we.iterrows()))
k.add("Heavy snow by crossing: " + ", ".join(f"{f} {v:+.1f}%" for f, v in wf.items()))

# =============================================================================================
# PART B - GOAL 4: congestion pricing
# =============================================================================================
print("\nPART B - Goal 4")
# B1 our data: 5 Jan - 31 May, 2025 vs 2024
def window(df, yr):
    return df[(df["DATE"] >= pd.Timestamp(yr, 1, 5)) & (df["DATE"] <= pd.Timestamp(yr, 5, 31))]
b1 = pd.concat([window(d, y).assign(Y=y) for y in (2024, 2025)]).groupby(["FAC_G2", "Y"])["TOTAL"].mean().unstack()
b1["CHANGE_PCT"] = (b1[2025] / b1[2024] - 1) * 100
b1 = b1.reindex(FAC_ORDER)
save_table(b1.round(1).reset_index(), "T3_cp_our_data_avg_daily_jan5_may31.csv")
k.add("Our data, avg vehicles/day 5 Jan-31 May 2025 vs 2024: " +
      ", ".join(f"{f} {b1.loc[f, 'CHANGE_PCT']:+.1f}%" for f in FAC_ORDER))

# B2 official full-year 2025 vs 2024 (Port Authority monthly reports)
off = pd.read_csv(_find("PANYNJ_official_monthly_2024_2025.csv"))
oy = off.groupby(["FAC_G2", "YEAR"])["VEHICLES"].sum().unstack().reindex(FAC_ORDER)
oy["CHANGE_PCT"] = (oy[2025] / oy[2024] - 1) * 100
oy["CHANGE_VEHICLES"] = oy[2025] - oy[2024]
save_table(oy.round(2).reset_index(), "T4_cp_official_full_year_2025_vs_2024.csv")
tot24, tot25 = off[off["YEAR"] == 2024]["VEHICLES"].sum(), off[off["YEAR"] == 2025]["VEHICLES"].sum()
k.add(f"OFFICIAL full year 2025 vs 2024 (all 6): {fmt_m(tot25)} vs {fmt_m(tot24)} ({(tot25 / tot24 - 1) * 100:+.2f}%).")
k.add("OFFICIAL by crossing: " + ", ".join(f"{f} {oy.loc[f, 'CHANGE_PCT']:+.1f}% ({oy.loc[f, 'CHANGE_VEHICLES']:+,.0f})"
                                           for f in FAC_ORDER))
om = off.pivot_table(index=["FAC_G2", "MONTH"], columns="YEAR", values="VEHICLES")
om["PCT"] = (om[2025] / om[2024] - 1) * 100
save_table(om.round(2).reset_index(), "T5_cp_official_monthly_change.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
a1.bar([FAC_NAME[f].replace(" ", "\n", 1) for f in FAC_ORDER], oy["CHANGE_PCT"],
       color=[RED if v < 0 else "#2E8B57" for v in oy["CHANGE_PCT"]])
for i, v in enumerate(oy["CHANGE_PCT"]):
    a1.text(i, v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
a1.axhline(0, color="black", lw=0.8); a1.set_ylim(oy["CHANGE_PCT"].min() - 1.5, oy["CHANGE_PCT"].max() + 1.5)
a1.set_ylabel("% change, full year 2025 vs 2024")
a1.set_title("Full year 2025 vs 2024 by crossing"); a1.tick_params(axis="x", labelsize=7)
for f in ["Lincoln", "Holland", "GWB"]:
    s = om.loc[f]["PCT"]
    a2.plot([MONTH_NAME[m] for m in s.index], s.values, marker="o", color=FAC_COLOR[f], label=FAC_NAME[f])
a2.axhline(0, color="black", lw=0.8); a2.set_ylabel("% change vs same month 2024"); a2.legend(fontsize=8)
a2.set_title("Month by month: the two tunnels vs the GWB")
fig.suptitle("Figure 5.1 - Traffic after congestion pricing (started 5 Jan 2025): official Port Authority counts",
             fontweight="bold")
save_fig(fig, "F5_1_cp_official_full_year.png",
         "Source: Port Authority of NY & NJ, Monthly Traffic and Percent of E-ZPass Usage 2024 and 2025 (eastbound; 2025 preliminary).")

# B3 time of day at the tunnels: tolled peak hours vs overnight
print("\n  Time of day (peak toll vs overnight)")
hh = h[h["FAC_G2"].isin(["Lincoln", "Holland", "GWB"])].copy()
hh = pd.concat([window(hh, y).assign(Y=y) for y in (2024, 2025)])
wkend = hh["DATE"].dt.dayofweek >= 5
hh["CRZ_PERIOD"] = np.where((~wkend & hh["HOUR"].between(5, 20)) | (wkend & hh["HOUR"].between(9, 20)),
                            "Peak toll hours", "Overnight (75% lower toll)")
b3 = hh.groupby(["FAC_G2", "CRZ_PERIOD", "Y"])["TOTAL"].sum().unstack()
b3 = b3.div(pd.concat([window(d, y).assign(Y=y) for y in (2024, 2025)]).groupby("Y")["DATE"].nunique(), axis=1)
b3["CHANGE_PCT"] = (b3[2025] / b3[2024] - 1) * 100
save_table(b3.round(1).reset_index(), "T6_cp_peak_vs_overnight.csv")
for (f, p), r in b3.iterrows():
    k.add(f"{f} - {p}: {r['CHANGE_PCT']:+.1f}% per day (5 Jan-31 May 2025 vs 2024)")

# B4 vehicle type at the tunnels
vt = pd.concat([window(d, y).assign(Y=y) for y in (2024, 2025)])
vt = vt[vt["FAC_G2"].isin(["Lincoln", "Holland", "GWB"])].groupby(["FAC_G2", "Y"])[["Autos", "Small_T", "Large_T", "Buses"]].mean()
vtc = (vt.xs(2025, level="Y") / vt.xs(2024, level="Y") - 1) * 100
save_table(vtc.round(1).reset_index(), "T7_cp_vehicle_type_change_pct.csv")
for f, r in vtc.iterrows():
    k.add(f"{f} vehicle types 2025 vs 2024: autos {r['Autos']:+.1f}%, small trucks {r['Small_T']:+.1f}%, "
          f"large trucks {r['Large_T']:+.1f}%, buses {r['Buses']:+.1f}%")

# B5 speeds Jan-Apr 2025 vs Jan-Apr 2024 (Port Authority speed sensors)
sp = pd.read_csv(_find("Facility_Mobility_Speeds.txt"), sep="\t")
sp["MONTH"] = pd.to_datetime(sp["Month_Year"]).dt.to_period("M")
code = {"GWB": "GWB", "LT": "Lincoln", "HT": "Holland", "GB": "Goethals", "OBX": "Outerbridge", "BB": "Bayonne"}
sp["FAC_G2"] = sp["Facility"].map(code)
sp = sp[sp["MONTH"].dt.month <= 4]
sp["Y"] = sp["MONTH"].dt.year
b5 = sp.groupby(["FAC_G2", "Direction", "Y"])["Avg_Speed"].mean().unstack()
b5["CHANGE_MPH"] = b5[2025] - b5[2024]; b5["CHANGE_PCT"] = (b5[2025] / b5[2024] - 1) * 100
b5 = b5.reindex(FAC_ORDER, level=0)
save_table(b5.round(1).reset_index(), "T8_cp_speed_change_jan_apr.csv")
eb = b5.xs("EB", level="Direction").reindex(FAC_ORDER)
fig, ax = plt.subplots(figsize=(9, 4.2))
xx = np.arange(len(FAC_ORDER))
ax.bar(xx - 0.2, eb[2024], 0.4, color=GREY, label="Jan-Apr 2024")
ax.bar(xx + 0.2, eb[2025], 0.4, color=NAVY, label="Jan-Apr 2025")
for i, (v, c) in enumerate(zip(eb[2025], eb["CHANGE_PCT"])):
    ax.text(i + 0.2, v + 0.6, f"{c:+.0f}%", ha="center", fontsize=8, color=RED if c > 5 else "black")
ax.set_xticks(xx); ax.set_xticklabels(FAC_ORDER); ax.set_ylabel("Average speed (mph)")
ax.set_title("Figure 5.2 - Average eastbound (into New York) speed, Jan-Apr 2025 vs 2024"); ax.legend()
save_fig(fig, "F5_2_cp_speed_change.png", "Source: Port Authority Facility Mobility Speeds (monthly averages).")
for (f, dirn), r in b5.iterrows():
    k.add(f"Speed {f} {dirn}: {r[2024]:.1f} -> {r[2025]:.1f} mph ({r['CHANGE_PCT']:+.1f}%)")

# B6 Bus Terminal passengers (busiest weekday sample)
pb = pd.read_csv(_find("Final_PABT_Bus_Passenger.csv"), parse_dates=["Start_Date"])
pb = pb[pb["Start_Date"].dt.month <= 5]
pb["Y"] = pb["Start_Date"].dt.year
pw = pb[pb["Y"].isin([2024, 2025])].groupby(["Y", "Start_Date"])[["Volume_Bus", "Volume_Passenger"]].sum()
pwy = pw.groupby("Y").mean()
k.add(f"Bus Terminal, Jan-May average per sampled day: passengers {pwy.loc[2024, 'Volume_Passenger']:,.0f} (2024) -> "
      f"{pwy.loc[2025, 'Volume_Passenger']:,.0f} (2025), {(pwy.loc[2025, 'Volume_Passenger'] / pwy.loc[2024, 'Volume_Passenger'] - 1) * 100:+.1f}%; "
      f"buses {(pwy.loc[2025, 'Volume_Bus'] / pwy.loc[2024, 'Volume_Bus'] - 1) * 100:+.1f}%.")
save_table(pwy.round(0).reset_index(), "T9_cp_bus_terminal_jan_may.csv")
k.save()
print("\nDONE. Results are in the outputs folder (start with KEY_NUMBERS.txt).")
