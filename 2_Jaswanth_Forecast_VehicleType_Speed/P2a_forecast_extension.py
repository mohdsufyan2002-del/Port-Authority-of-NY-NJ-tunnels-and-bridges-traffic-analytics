"""
P2a_forecast_extension.py  -  Goal 5 (forecast) + Goal 6 (Python rebuild)  (Jaswanth Prasad Vemulapalli)
Re-uses the WINNING AutoTS model from PPR2 (same algorithm, same settings - no new search) and:
  1. extends the forecast to December 2030 (five years - the same horizon as PPR2; see README),
  2. checks the 2025 forecast against the OFFICIAL Port Authority 2025 counts,
  3. saves annual + monthly forecast tables (with 90% ranges) for the report and Power BI.
Needs: the AutoTS environment you used in PPR2 (conda activate autots_env, or whatever you named it).
Run:  python P2a_forecast_extension.py      (about 1-3 minutes)
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from autots import model_forecast
from final_common import (_find, save_fig, save_table, KeyNumbers, FAC_ORDER, FAC_NAME, FAC_COLOR,
                          NAVY, GREY, RED, HERE, fmt_m)

SEED = 6625
LAST_FORECAST_YEAR = 2030          # five years ahead, as in PPR2; see README
k = KeyNumbers("GOAL 5 - FORECAST: KEY NUMBERS (Jaswanth)")

# ---------------------------------------------------------------- 1. data + winning model from PPR2
wide = pd.read_csv(_find("monthly_facility_wide.csv"), parse_dates=["MONTH_START"]).set_index("MONTH_START")
y = wide[FAC_ORDER].asfreq("MS").astype(float)
last = y.index[-1]
horizon = (LAST_FORECAST_YEAR - last.year) * 12 + (12 - last.month)
s = json.load(open(_find("best_model_settings.json")))
k.add(f"Winning model from PPR2: {s['winning_model']} (re-used with the exact same settings).")
k.add(f"History: {y.index[0]:%b %Y} - {last:%b %Y} ({len(y)} months). Forecast: {horizon} months to Dec {LAST_FORECAST_YEAR}.")

pred = model_forecast(model_name=s["winning_model"], model_param_dict=s["hyperparameters"],
                      model_transform_dict=s["transformations"], df_train=y, forecast_length=horizon,
                      frequency="MS", prediction_interval=0.9, random_seed=SEED, verbose=0)
fc, lo, hi = (p.clip(lower=0) for p in (pred.forecast, pred.lower_forecast, pred.upper_forecast))

# ---------------------------------------------------------------- 2. annual table
both = pd.concat([y, fc])
annual = both.groupby(both.index.year).sum()[FAC_ORDER]
annual["ALL_FACILITIES"] = annual.sum(axis=1)
annual["LOW_90"] = pd.concat([y, lo]).groupby(lambda x: x.year).sum().sum(axis=1)
annual["HIGH_90"] = pd.concat([y, hi]).groupby(lambda x: x.year).sum().sum(axis=1)
annual["TYPE"] = np.where(annual.index < last.year, "Actual",
                          np.where(annual.index == last.year, "Actual Jan-May + Forecast", "Forecast"))
annual.index.name = "YEAR"
save_table(annual.round(0).reset_index(), "T1_forecast_annual_to_2030.csv")
show = annual.copy(); num = show.columns.drop("TYPE"); show[num] = (show[num] / 1e6).round(2)
save_table(show.reset_index(), "T1b_forecast_annual_millions.csv")
monthly = (fc.stack().rename("FORECAST").to_frame().join(lo.stack().rename("LOW_90")).join(hi.stack().rename("HIGH_90")))
monthly.index.names = ["MONTH_START", "FAC_G2"]
save_table(monthly.round(0).reset_index(), "T2_forecast_monthly_to_2030.csv")
hist = y.stack().rename("ACTUAL").reset_index().rename(columns={"level_1": "FAC_G2"})
save_table(hist, "T3_actual_monthly_2013_2025.csv")      # for Power BI (actual + forecast on one chart)

for yr in (2026, 2028, LAST_FORECAST_YEAR):
    r = annual.loc[yr]
    k.add(f"{yr}: {fmt_m(r.ALL_FACILITIES)} (90% range {fmt_m(r.LOW_90)} - {fmt_m(r.HIGH_90)}).")
k.add("By crossing in " + str(LAST_FORECAST_YEAR) + ": " +
      ", ".join(f"{f} {annual.loc[LAST_FORECAST_YEAR, f] / 1e6:.2f}M" for f in FAC_ORDER))
k.add("Change vs 2024 actual: " + ", ".join(
    f"{f} {(annual.loc[LAST_FORECAST_YEAR, f] / annual.loc[2024, f] - 1) * 100:+.1f}%" for f in FAC_ORDER))

# ---------------------------------------------------------------- 3. check vs OFFICIAL 2025
off = pd.read_csv(_find("PANYNJ_official_monthly_2024_2025.csv"))
o25 = off[off["YEAR"] == 2025].groupby("FAC_G2")["VEHICLES"].sum().reindex(FAC_ORDER)
chk = pd.DataFrame({"OUR_2025_FORECAST": annual.loc[2025, FAC_ORDER], "OFFICIAL_2025": o25})
chk.loc["ALL"] = chk.sum()
chk["ERROR_PCT"] = (chk["OUR_2025_FORECAST"] / chk["OFFICIAL_2025"] - 1) * 100
save_table(chk.round(2).reset_index().rename(columns={"index": "FAC_G2"}), "T4_check_2025_vs_official.csv")
k.add(f"CHECK: our 2025 total {fmt_m(chk.loc['ALL', 'OUR_2025_FORECAST'])} vs official {fmt_m(chk.loc['ALL', 'OFFICIAL_2025'])} "
      f"-> error {chk.loc['ALL', 'ERROR_PCT']:+.2f}%.")
k.add("Error by crossing: " + ", ".join(f"{f} {chk.loc[f, 'ERROR_PCT']:+.1f}%" for f in FAC_ORDER))
o_jun_dec = off[(off["YEAR"] == 2025) & (off["MONTH"] >= 6)].groupby("FAC_G2")["VEHICLES"].sum().sum()
f_jun_dec = fc[(fc.index.year == 2025)].sum().sum()
k.add(f"Pure out-of-sample test (Jun-Dec 2025, months the model never saw): forecast {fmt_m(f_jun_dec)} vs official "
      f"{fmt_m(o_jun_dec)} -> error {(f_jun_dec / o_jun_dec - 1) * 100:+.2f}%.")

# ---------------------------------------------------------------- 4. charts
fig, ax = plt.subplots(figsize=(11, 4.8))
act = annual[annual["TYPE"] == "Actual"]["ALL_FACILITIES"] / 1e6
fut = annual[annual["TYPE"] != "Actual"]
ax.plot(act.index, act.values, marker="o", color=NAVY, label="Actual")
ax.plot(fut.index, fut["ALL_FACILITIES"] / 1e6, marker="o", ls="--", color=RED, label="Forecast")
ax.fill_between(fut.index, fut["LOW_90"] / 1e6, fut["HIGH_90"] / 1e6, color=RED, alpha=0.15, label="90% range")
ax.scatter([2025], [o25.sum() / 1e6], marker="*", s=180, color="#2E8B57", zorder=5, label="Official 2025 (Port Authority)")
ax.set_xticks(annual.index); ax.tick_params(axis="x", rotation=45)
ax.set_ylabel("Millions of vehicles per year"); ax.legend(fontsize=8, loc="lower left")
ax.set_title(f"Figure 6.1 - Vehicles per year, all six crossings: actual 2013-2024 and forecast to {LAST_FORECAST_YEAR}")
save_fig(fig, "F6_1_forecast_all_facilities.png", f"Source: Group 2 Model 1 (AutoTS, {s['winning_model']}); official 2025 from panynj.gov.")

fig, axes = plt.subplots(2, 3, figsize=(12.5, 6), sharex=True)
for ax, f in zip(axes.ravel(), FAC_ORDER):
    a = y[f].resample("YS").sum(); a = a[a.index.year < last.year] / 1e6
    ax.plot(a.index.year, a.values, color=FAC_COLOR[f], marker="o", ms=3)
    ff = annual.loc[last.year:, f] / 1e6
    ax.plot(ff.index, ff.values, color=FAC_COLOR[f], ls="--")
    ax.set_title(FAC_NAME[f], fontsize=10); ax.tick_params(labelsize=7)
fig.suptitle(f"Figure 6.2 - Vehicles per year by crossing (millions): actual and forecast to {LAST_FORECAST_YEAR}", fontweight="bold")
save_fig(fig, "F6_2_forecast_by_facility.png", "Source: Group 2 Model 1 (AutoTS).")

# busiest forecast month (seasonal peak) for planning
mf = monthly.reset_index(); mf["YEAR"] = mf["MONTH_START"].dt.year; mf["MONTH"] = mf["MONTH_START"].dt.month
pk = mf[mf["YEAR"] == 2030].groupby("MONTH")["FORECAST"].sum()
k.add(f"Busiest forecast month in 2030: month {pk.idxmax()} ({pk.max() / 1e6:.2f}M); quietest: month {pk.idxmin()} ({pk.min() / 1e6:.2f}M).")
k.save()
print("\nDONE. Results are in the outputs folder (start with KEY_NUMBERS.txt).")
