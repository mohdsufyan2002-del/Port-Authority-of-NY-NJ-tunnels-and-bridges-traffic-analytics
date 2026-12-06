"""
P6_build_powerbi_tables.py  -  builds every table the Power BI dashboard needs  (Mohammed Aslam Sufyan)
Output: the folder "PowerBI_Data" with small, clean CSV files (the .pbix stays small enough for GitHub).
"""
import os
import shutil
import numpy as np
import pandas as pd
from final_common import (load_daily, load_hourly, normal_period, effect_vs_normal_days, _find, KeyNumbers,
                          FAC_ORDER, FAC_NAME, DAY_ORDER, MONTH_NAME, HERE,
                          COVID_START, COVID_END)

PBI = os.path.join(HERE, "PowerBI_Data")
os.makedirs(PBI, exist_ok=True)
k = KeyNumbers("POWER BI TABLES - CHECK NUMBERS")


def save(df, name):
    df.to_csv(os.path.join(PBI, name), index=False)
    print(f"  {name:<36} {len(df):>8,} rows")




def weather(df):
    """Same weather groups as Q1 (Subhechha, Figure 2.2)."""
    return np.select([df["IS_HEAVY_SNOW"] == 1, df["SNOW_MM"] > 0, df["IS_HEAVY_RAIN"] == 1, df["PRECIP_MM"] > 0,
                      df["IS_HOT"] == 1, df["IS_FREEZING"] == 1],
                     ["Heavy snow (50 mm+)", "Light snow", "Heavy rain (10 mm+)", "Light rain",
                      "Hot dry day (32C+)", "Freezing dry day"], "Dry")

d_all = load_daily(complete_only=False)
d = load_daily()
h = load_hourly()

# ---------------------------------------------------------------- dimensions
fac = pd.DataFrame({"FAC_G2": FAC_ORDER, "FACILITY_NAME": [FAC_NAME[f] for f in FAC_ORDER],
                    "TYPE": ["Bridge", "Tunnel", "Tunnel", "Bridge", "Bridge", "Bridge"],
                    "GROUP": ["George Washington Bridge", "Hudson River tunnels", "Hudson River tunnels",
                              "Staten Island bridges", "Staten Island bridges", "Staten Island bridges"],
                    "SORT": range(1, 7)})
save(fac, "Dim_Facility.csv")
cal = d_all.drop_duplicates("DATE")[["DATE", "YEAR", "MONTH", "QUARTER", "WEEK_OF_YEAR", "DAY_NAME", "IS_WEEKEND",
                                     "SEASON", "HOLIDAY", "EVENT", "IS_COVID", "IS_POST_CONGESTION_PRICING"]].copy()
cal["MONTH_NAME"] = cal["MONTH"].map(MONTH_NAME)
cal["DAY_NAME"] = cal["DAY_NAME"].astype(str)
cal["DAY_SORT"] = cal["DAY_NAME"].map({x: i for i, x in enumerate(DAY_ORDER, 1)}).astype(int)
cal["SEASON_SORT"] = cal["SEASON"].map({"Winter": 1, "Spring": 2, "Summer": 3, "Fall": 4})
cal["PERIOD"] = np.where(cal["IS_COVID"] == 1, "COVID (16 Mar 2020 - 15 Jun 2021)",
                         np.where(cal["IS_POST_CONGESTION_PRICING"] == 1, "After congestion pricing (2025)", "Normal"))
save(cal.sort_values("DATE"), "Dim_Date.csv")

# ---------------------------------------------------------------- daily fact
fd = d_all.assign(WEATHER=weather(d_all))[["DATE", "FAC_G2", "TOTAL", "VIOLATION", "CASH", "EZPASS", "Autos", "Small_T", "Large_T", "Buses",
            "PRECIP_MM", "SNOW_MM", "TEMP_AVG_C", "VALID_DAY", "WEATHER"]].copy()
save(fd, "Fact_Daily.csv")
y24 = fd[fd["DATE"].dt.year == 2024]
k.add(f"CHECK 2024 total vehicles = {y24['TOTAL'].sum():,.0f} (should be about 122.4 million); "
      f"violations = {y24['VIOLATION'].sum():,.0f} ({y24['VIOLATION'].sum() / y24['TOTAL'].sum() * 100:.2f}%).")

# ---------------------------------------------------------------- hour profile (sums, so Power BI can average correctly)
hn = h.copy()
hn["DAY_NAME"] = hn["DAY_NAME"].astype(str)
hn["PERIOD"] = np.where(hn["DATE"].between(COVID_START, COVID_END), "COVID", "Normal")
keys = ["FAC_G2", "YEAR", "PERIOD", "DAY_NAME", "HOUR"]
days = hn.groupby(keys[:-1])["DATE"].nunique().rename("DAYS")
hp = hn.groupby(keys)[["TOTAL", "VIOLATION", "Autos", "Small_T", "Large_T", "Buses"]].sum().join(days, on=keys[:-1])
hp = hp.reset_index().rename(columns={"TOTAL": "VEHICLES", "VIOLATION": "VIOLATIONS"})
hp["DAY_SORT"] = hp["DAY_NAME"].map({x: i for i, x in enumerate(DAY_ORDER, 1)})
hp["DAY_TYPE"] = np.where(hp["DAY_NAME"].isin(["Saturday", "Sunday"]), "Weekend", "Weekday")
hp["HOUR_LABEL"] = hp["HOUR"].map(lambda x: f"{x:02d}:00")
save(hp[["FAC_G2", "YEAR", "PERIOD", "DAY_NAME", "DAY_SORT", "DAY_TYPE", "HOUR", "HOUR_LABEL", "DAYS", "VEHICLES",
         "VIOLATIONS", "Autos", "Small_T", "Large_T", "Buses"]], "Fact_HourProfile.csv")

# ---------------------------------------------------------------- holiday / event / weather effects
he = effect_vs_normal_days(d, "HOLIDAY"); ee = effect_vs_normal_days(d, "EVENT")
save(he.assign(YEAR=he["DATE"].dt.year, PCT_DIFF=he["PCT_DIFF"].round(2)), "Fact_HolidayEffect.csv")
save(ee.assign(YEAR=ee["DATE"].dt.year, PCT_DIFF=ee["PCT_DIFF"].round(2)), "Fact_EventEffect.csv")
x = normal_period(d).copy()
x["WEATHER"] = weather(x)
x["KEY"] = x["FAC_G2"] + "_" + x["YEAR"].astype(str) + "_" + x["MONTH"].astype(str) + "_" + x["IS_WEEKEND"].astype(str)
x["DRY_BASE"] = x["KEY"].map(x[x["WEATHER"] == "Dry"].groupby("KEY")["TOTAL"].mean())
x = x.dropna(subset=["DRY_BASE"])
we = x[x["WEATHER"] != "Dry"].groupby(["FAC_G2", "WEATHER"]).agg(VEHICLES=("TOTAL", "sum"), DRY_BASE=("DRY_BASE", "sum"),
                                                                 DAYS=("DATE", "nunique")).reset_index()
save(we, "Fact_WeatherEffect.csv")

# ---------------------------------------------------------------- congestion pricing, speeds, bus terminal
off = pd.read_csv(_find("PANYNJ_official_monthly_2024_2025.csv"))
off["MONTH_NAME"] = off["MONTH"].map(MONTH_NAME)
save(off, "Fact_Official_Monthly_2024_2025.csv")
sp = pd.read_csv(_find("Facility_Mobility_Speeds.txt"), sep="\t")
sp["FAC_G2"] = sp["Facility"].map({"GWB": "GWB", "LT": "Lincoln", "HT": "Holland", "GB": "Goethals",
                                   "OBX": "Outerbridge", "BB": "Bayonne"})
sp["MONTH_START"] = pd.to_datetime(sp["Month_Year"]).dt.to_period("M").dt.to_timestamp()
sp = sp[sp["MONTH_START"] != "2024-12-01"]          # data error month (PPR1 Section 3.4)
sp["DIRECTION"] = sp["Direction"].map({"EB": "Eastbound (into NY)", "WB": "Westbound"})
save(sp[["FAC_G2", "DIRECTION", "MONTH_START", "Freeflow", "Avg_Speed"]], "Fact_Speed.csv")
pb = pd.read_csv(_find("Final_PABT_Bus_Passenger.csv"), parse_dates=["Start_Date"])
save(pb.groupby("Start_Date")[["Volume_Bus", "Volume_Passenger"]].sum().reset_index(), "Fact_BusTerminal.csv")
am = d_all.assign(MONTH_START=d_all["DATE"].dt.to_period("M").dt.to_timestamp()).groupby(
    ["MONTH_START", "FAC_G2"])["TOTAL"].sum().reset_index().rename(columns={"TOTAL": "ACTUAL"})
save(am, "Fact_Actual_Monthly.csv")

# ---------------------------------------------------------------- model outputs (forecast, Model 2)
def find_output(name):
    """Model output tables live in the other team folders (outputs) - search the whole project folder."""
    for root, _, files in os.walk(os.path.dirname(HERE)):
        if name in files and "PowerBI_Data" not in root:
            return os.path.join(root, name)
    return _find(name)


for src, name in [("T1_forecast_annual_to_2030.csv", "Fact_Forecast_Annual.csv"),
                  ("T2_forecast_monthly_to_2030.csv", "Fact_Forecast_Monthly.csv"),
                  ("T0_model2_importance_top10.csv", "Fact_Model2_Importance.csv"),
                  ("T1_top5_factors_size_of_effect.csv", "Fact_Top5_Factors.csv")]:
    shutil.copy(find_output(src), os.path.join(PBI, name)); print(f"  {name:<36} copied")
imp = pd.read_csv(os.path.join(PBI, "Fact_Model2_Importance.csv"))
imp.insert(1, "FACTOR", imp["variable"].map({"YEAR": "Year", "FAC_G2": "Crossing (facility)", "IS_COVID_PERIOD": "COVID period",
    "MONTH": "Month", "WEEK_OF_YEAR": "Week of year", "DAY_NAME": "Day of week", "PRECIP_MM": "Rain (mm)",
    "TEMP_AVG_C": "Temperature", "IS_WEEKEND": "Weekend", "SNOW_MM": "Snow (mm)"}))
imp.rename(columns={"pct": "IMPORTANCE_PCT"}).to_csv(os.path.join(PBI, "Fact_Model2_Importance.csv"), index=False)
k.save("CHECK_NUMBERS.txt")
