# Port Authority of NY & NJ – Tunnels & Bridges Traffic Analytics
**BANL 6900-01 · Group 2 · Fall 2026 · Project portfolio**

Team: Mohammed Aslam Sufyan, Jaswanth Prasad Vemulapalli, Subhechha Khatri, Adeniyi Adenekan, Zadid, Saiyam

This folder holds the final code, the results it produced, the data behind the Power BI dashboard, and the model evidence from Project Progress Report 2. Every number in the report, slides and dashboard comes from the `outputs` folders here. A short list of all key numbers is in **Results_Summary.docx**.

## Files in this repository

| File or folder | Contents |
|---|---|
| `Fall 2026_6900_01_Group 2_Project Document.pdf` | Final report: answers to all six questions and recommendations |
| `Fall 2026_6900_01_Group 2_Dashboard.pbix` | Power BI dashboard (all data imported; opens without other files) |
| `Fall 2026_6900_01_Group 2_Presentation.pptx` | Final presentation |
| `Project Resources.docx` | Data sources, technologies and tools used |
| `Results_Summary.docx` | All key numbers in one place |
| `shared_data/` | Small source files; the large data files are in the Dataset zip on Canvas |
| `1_` to `5_` folders | Python code, outputs and model evidence for each question |

## 1. Questions and where the answers are

| Question | Folder | Results |
|---|---|---|
| Q1 – Which factors drive traffic (top five, weather, COVID)? | `3_Subhechha_Factors_CongestionPricing` | `outputs/Q1_Factors_and_Q4_Congestion_Pricing` |
| Q2 – How many toll violators, when and where? | `4_Adeniyi_TollViolators` | `outputs/Q2_Toll_Violators` |
| Q3 – When is traffic highest (year, month, week, weekday, hour, holidays, NYC events)? | `5_Zadid_BusiestTimes` | `outputs/Q3_Busiest_Times` |
| Q3 – Vehicle types and speeds | `2_Jaswanth_Forecast_VehicleType_Speed` | `outputs/Q3_Vehicle_Type_and_Speeds` |
| Q4 – Effect of NYC congestion pricing (from 5 Jan 2025) | `3_Subhechha_Factors_CongestionPricing` | `outputs/Q1_Factors_and_Q4_Congestion_Pricing` |
| Q5 – Traffic forecast to 2030 (five years, as in PPR2) | `2_Jaswanth_Forecast_VehicleType_Speed` | `outputs/Q5_Forecast_to_2030` |
| Q6 – Models rebuilt in Python | folders 2, 3, 4 | `PPR2_model_evidence` + outputs |
| Dashboard data | `1_Mohammed_PowerBI_Dashboard` | `PowerBI_Data` (15 tables, DAX measures, theme) |

## 2. The three models

| Model | Question | Tool and winner | Result |
|---|---|---|---|
| Model 1 | Q5 forecast | AutoTS, 4,442 models compared (seed 6625); winner Last Value Naive with seasonal difference (settings in `best_model_settings.json`) | sMAPE 2.38%; 2025 forecast within 0.40% of the official count |
| Model 2 | Q1 factors | H2O AutoML, 24 models; winner Gradient Boosting (144 trees, depth 10); rebuilt in Python | Test R² 0.911 (Python 0.910) |
| Model 3 | Q2 violators | H2O AutoML classification of high-violation hours, 15 models; winner XGBoost; rebuilt in Python | AUC 0.890 (Python 0.891); F1 0.672 at threshold 0.310 |

## 3. Data

Put the two large tables from **Fall 2026_6900_01_Group 2_Dataset.zip** into `shared_data` before running any script:

- `hourly_facility.csv` – 643,802 rows: one row per crossing per hour, 1 Jan 2013 – 31 May 2025.
- `daily_facility.csv` – 27,157 rows: one row per crossing per day, with Central Park weather.

Both were built from the Port Authority's 5,383,378 lane-hour records by adding up the lanes of each crossing. Counts are **eastbound only** (into New York), because tolls are collected only in that direction.

Small files already in `shared_data`:
- official Port Authority monthly traffic counts 2024–2025 (2025 preliminary);
- facility speeds (Jan 2024 – Apr 2025);
- Bus Terminal counts;
- monthly totals used by the forecast.

## 4. Rules used everywhere (in `final_common.py`)

- **Totals** use every recorded day. Our 2024 total is 122,424,494 vehicles; the official count is 122,424,443.
- **Averages** leave out 97 crossing-days when a crossing was closed or half closed for construction: 96 Bayonne Bridge days in 2014–2019 and 1 Goethals day in June 2017. A day is left out when:
  - traffic was below half of that crossing's normal level for the month,
  - **and** there was no heavy snow,
  - **and** it was outside the COVID period.
- **The COVID period** (16 Mar 2020 – 15 Jun 2021) is left out of "typical" patterns.
- **Holidays and NYC events** are each compared with ordinary days at the same crossing, on the same weekday, within three weeks. The sources for every event date are in `5_Zadid_BusiestTimes/outputs/Q3_Busiest_Times/EVENT_DATE_SOURCES.txt`.

## 5. How to run (optional – all results are already in the outputs folders)

1. Install Python 3.10+ and the packages: `pip install pandas numpy matplotlib`. Only `P2a_forecast_extension.py` also needs `pip install autots`.
2. Put the two dataset files into `shared_data` (Section 3).
3. Open a terminal in a code folder and run its script, for example `cd 5_Zadid_BusiestTimes` then `python P5_busiest_times.py`. Each script writes its tables (CSV), charts (PNG) and a `KEY_NUMBERS.txt` into that folder's `outputs`.
4. Run order:
   - `P2a`, `P2b`, `P3`, `P4` and `P5` can run in any order.
   - Run `P6_build_powerbi_tables.py` last, because it collects the forecast and Model 2 tables from the other folders.

Running a script again gives exactly the same numbers. All five analysis scripts were re-run on the final data and match the saved results.

## 6. Outside sources used

- Port Authority of NY & NJ, monthly traffic and E-ZPass usage reports, 2024 and 2025 (panynj.gov).
- NOAA daily weather, Central Park station.
- 2025 E-ZPass peak car toll ($16.06), from public toll tables. It is used only for one illustration ($69.0 million of 2024 tolls at risk).
- Event dates:
  - United Nations (General Assembly),
  - New York Road Runners (Marathon),
  - NYC St. Patrick's Day Parade, Inc.,
  - Heritage of Pride,
  - National Puerto Rican Day Parade, Inc.,
  - Bike New York,
  - NFL (Super Bowl XLVIII),
  - USCCB (2015 Papal visit).
