"""
Milestone 3: Wind-Only Time-Series Power Model (8,760 Hours, Real 2025 Data)
----------------------------------------------------------------------------
Inputs (from Milestones 1 & 2):
  - site_and_turbine_specs.json
  - gujarat_resource_hourly_REAL.csv
  - tamilnadu_resource_hourly_REAL.csv

Outputs (direct inputs to Milestones 5-8):
  - P_wind_hourly_2025.csv
  - milestone3_wind_analysis.png
"""

import json
import os
import tempfile
from pathlib import Path

_mpl_dir = os.path.expanduser("~/.matplotlib")
if not (os.path.isdir(_mpl_dir) and os.access(_mpl_dir, os.W_OK)):
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

# pyrefly: ignore[missing-import]
import matplotlib
matplotlib.use("Agg")
# pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore[missing-import]

OUT_DIR = Path("/Users/kamalkantapatra/Downloads/project files")

# 1. Load Milestone 1 specs
with open(OUT_DIR / "site_and_turbine_specs.json", "r") as f:
    specs = json.load(f)

wt = specs["conversion_units"]["NREL_5MW"]
P_RATED = float(wt["rated_power_MW"])         # 5.0 MW
V_IN = float(wt["cut_in_wind_speed_ms"])      # 3.0 m/s
V_RATED = float(wt["rated_wind_speed_ms"])    # 11.4 m/s
V_OUT = float(wt["cut_out_wind_speed_ms"])    # 25.0 m/s

# Standard single-turbine offshore availability + electrical collection efficiency (10% total loss)
ETA_NET = 0.90


def nrel_5mw_power_curve(v: np.ndarray) -> np.ndarray:
    """Piecewise cubic power curve (MW) for NREL 5-MW offshore wind turbine."""
    v = np.asarray(v, dtype=float)
    p = np.zeros_like(v)
    region2 = (v >= V_IN) & (v < V_RATED)
    region3 = (v >= V_RATED) & (v <= V_OUT)
    p[region2] = P_RATED * ((v[region2] ** 3 - V_IN ** 3) / (V_RATED ** 3 - V_IN ** 3))
    p[region3] = P_RATED
    return p


# 2. Load real 2025 hourly datasets from Milestone 2
df_guj = pd.read_csv(OUT_DIR / "gujarat_resource_hourly_REAL.csv")
df_tn = pd.read_csv(OUT_DIR / "tamilnadu_resource_hourly_REAL.csv")

assert len(df_guj) == 8760 and len(df_tn) == 8760, "Expected 8,760 hourly rows!"
assert (df_guj["timestamp_ist"] == df_tn["timestamp_ist"]).all(), "Timestamp mismatch!"

# 3. Compute hourly Gross and Net Wind Power (MW)
guj_p_gross = nrel_5mw_power_curve(df_guj["wind_speed_90m_ms"].to_numpy())
guj_p_net = guj_p_gross * ETA_NET

tn_p_gross = nrel_5mw_power_curve(df_tn["wind_speed_90m_ms"].to_numpy())
tn_p_net = tn_p_gross * ETA_NET

# 4. Save unified Milestone 3 output CSV
out_df = pd.DataFrame({
    "timestamp_ist": df_guj["timestamp_ist"],
    "hour_of_year": df_guj["hour_of_year"],
    "month": df_guj["month"],
    "gujarat_wind_90m_ms": df_guj["wind_speed_90m_ms"],
    "gujarat_P_wind_gross_MW": np.round(guj_p_gross, 4),
    "gujarat_P_wind_net_MW": np.round(guj_p_net, 4),
    "tamilnadu_wind_90m_ms": df_tn["wind_speed_90m_ms"],
    "tamilnadu_P_wind_gross_MW": np.round(tn_p_gross, 4),
    "tamilnadu_P_wind_net_MW": np.round(tn_p_net, 4),
})
out_df.to_csv(OUT_DIR / "P_wind_hourly_2025.csv", index=False)

# 5. Compute and print engineering KPIs
def summarize_site(name: str, p_gross: np.ndarray, p_net: np.ndarray, months: pd.Series):
    aep_gross_mwh = float(np.sum(p_gross))
    aep_net_mwh = float(np.sum(p_net))
    cf_gross = aep_gross_mwh / (P_RATED * 8760.0) * 100.0
    cf_net = aep_net_mwh / (P_RATED * 8760.0) * 100.0
    mean_net = float(np.mean(p_net))
    std_net = float(np.std(p_net))
    cv_net = std_net / mean_net
    zero_hrs = int(np.sum(p_gross == 0.0))
    rated_hrs = int(np.sum(p_gross >= P_RATED - 1e-9))
    max_ramp = float(np.max(np.abs(np.diff(p_net))))
    monthly_net_gwh = pd.Series(p_net).groupby(months).sum() / 1000.0

    print(f"=== {name} (NREL 5-MW, Real 2025) ===")
    print(f"  Gross AEP: {aep_gross_mwh:,.1f} MWh/yr ({aep_gross_mwh/1000:.2f} GWh/yr) | Gross CF: {cf_gross:.2f}%")
    print(f"  Net AEP (eta=0.90): {aep_net_mwh:,.1f} MWh/yr ({aep_net_mwh/1000:.2f} GWh/yr) | Net CF: {cf_net:.2f}%")
    print(f"  Net Power Mean +/- SD: {mean_net:.3f} +/- {std_net:.3f} MW | Coeff. of Variation (CV): {cv_net:.2f}")
    print(f"  Zero-Output Hours: {zero_hrs} ({zero_hrs/8760*100:.1f}%) | Rated-Output Hours: {rated_hrs} ({rated_hrs/8760*100:.1f}%)")
    print(f"  Max 1-hr Ramp Rate (Net): {max_ramp:.3f} MW/hr")
    print(f"  Peak Month: Month {monthly_net_gwh.idxmax()} ({monthly_net_gwh.max():.2f} GWh) | Min Month: Month {monthly_net_gwh.idxmin()} ({monthly_net_gwh.min():.2f} GWh)")
    return monthly_net_gwh


guj_m_gwh = summarize_site("Gujarat (Pipavav / GoK)", guj_p_gross, guj_p_net, df_guj["month"])
tn_m_gwh = summarize_site("Tamil Nadu (Tuticorin / GoM)", tn_p_gross, tn_p_net, df_tn["month"])

# 6. Generate publication-ready 3-panel figure
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig = plt.figure(figsize=(13, 8.2), dpi=180)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.35, wspace=0.25)

# Panel A: NREL 5-MW Power Curve
ax1 = fig.add_subplot(gs[0, 0])
v_grid = np.linspace(0, 28, 400)
p_grid_g = nrel_5mw_power_curve(v_grid)
p_grid_n = p_grid_g * ETA_NET
ax1.plot(v_grid, p_grid_g, color="#1f4e79", lw=2.2, label="Gross Terminal Power")
ax1.plot(v_grid, p_grid_n, color="#2e8b57", lw=2.0, ls="--", label="Net Power (90% eff.)")
ax1.axvline(V_IN, color="#888888", ls=":", lw=1.2)
ax1.axvline(V_RATED, color="#888888", ls=":", lw=1.2)
ax1.axvline(V_OUT, color="#cc4444", ls=":", lw=1.2)
ax1.text(V_IN + 0.3, 0.35, "Cut-in\n3.0 m/s", fontsize=8.5, color="#555555")
ax1.text(V_RATED + 0.3, 1.0, "Rated\n11.4 m/s", fontsize=8.5, color="#555555")
ax1.text(V_OUT - 4.2, 2.3, "Cut-out\n25.0 m/s", fontsize=8.5, color="#aa3333")
ax1.set_title("(a) NREL 5-MW Offshore Turbine Power Curve", fontweight="bold")
ax1.set_xlabel("Hub-Height Wind Speed at 90 m (m/s)")
ax1.set_ylabel("Electrical Power Output (MW)")
ax1.set_xlim(0, 28)
ax1.set_ylim(0, 5.6)
ax1.legend(loc="upper left", frameon=False, fontsize=8.5)

# Panel B: Monthly Net Energy Production (GWh)
ax2 = fig.add_subplot(gs[0, 1])
month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
x = np.arange(12)
width = 0.38
ax2.bar(x - width / 2, guj_m_gwh.values, width, color="#1f77b4", label="Gujarat (Pipavav)")
ax2.bar(x + width / 2, tn_m_gwh.values, width, color="#ff7f0e", label="Tamil Nadu (Tuticorin)")
ax2.set_title("(b) Monthly Net Wind Energy Production (Real 2025)", fontweight="bold")
ax2.set_xlabel("Month (2025)")
ax2.set_ylabel("Net Wind Energy (GWh / month)")
ax2.set_xticks(x)
ax2.set_xticklabels(month_labels)
ax2.legend(loc="upper right", frameon=False, fontsize=8.5)

# Panel C: 15-Day Sample Hourly Time Series (March 1-15, 2025 - Pre-monsoon variability)
ax3 = fig.add_subplot(gs[1, :])
mask_15d = (df_guj["hour_of_year"] >= 1417) & (df_guj["hour_of_year"] <= 1776)  # Mar 1 - Mar 15
days = (df_guj.loc[mask_15d, "hour_of_year"].to_numpy() - 1417) / 24.0 + 1.0
ax3.plot(days, out_df.loc[mask_15d, "gujarat_P_wind_net_MW"], color="#1f77b4", lw=1.4, label="Gujarat Net Wind Power (MW)")
ax3.plot(days, out_df.loc[mask_15d, "tamilnadu_P_wind_net_MW"], color="#ff7f0e", lw=1.4, alpha=0.88, label="Tamil Nadu Net Wind Power (MW)")
ax3.axhline(P_RATED * ETA_NET, color="#444444", ls="--", lw=1.0, label="Net Rated Cap (4.5 MW)")
ax3.set_title("(c) Sample 15-Day Hourly Net Wind Power Output (1–15 March 2025) — Demonstrating Intermittency", fontweight="bold")
ax3.set_xlabel("Day of March 2025")
ax3.set_ylabel("Net Wind Power Output (MW)")
ax3.set_xlim(1, 16)
ax3.set_ylim(-0.15, 4.9)
ax3.legend(loc="upper right", frameon=False, ncol=3, fontsize=8.5)

fig.suptitle("Milestone 3: Wind-Only Power Model Results (1 × NREL 5-MW, Real 2025 ERA5 Data)", fontsize=13, fontweight="bold", y=0.98)
plt.savefig(OUT_DIR / "milestone3_wind_analysis.png", bbox_inches="tight")
plt.close()
print("Saved P_wind_hourly_2025.csv and milestone3_wind_analysis.png successfully.")