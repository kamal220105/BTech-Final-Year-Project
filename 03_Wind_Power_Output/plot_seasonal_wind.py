"""
Seasonal Wind Power vs. Time Plots (Summer, Rainy/Monsoon, Winter)
------------------------------------------------------------------
Uses 100% real 2025 hourly output from P_wind_hourly_2025.csv.
Plots both:
  - 15-day hourly Power vs. Time for representative Summer (Apr), Rainy (Jul), and Winter (Jan) windows
  - Full-season summary statistics (Summer: Mar-May, Rainy: Jun-Sep, Winter: Dec-Feb)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path("/Users/kamalkantapatra/Downloads/project files")
df = pd.read_csv(OUT_DIR / "P_wind_hourly_2025.csv")
df["timestamp"] = pd.to_datetime(df["timestamp_ist"])

# Standard Indian 3-season classification for summary stats
seasons_def = {
    "Summer (Mar–May)": [3, 4, 5],
    "Rainy / Monsoon (Jun–Sep)": [6, 7, 8, 9],
    "Winter (Dec–Feb)": [12, 1, 2],
}

print("=== Seasonal Wind-Only Summary (Net Power, 1 x NREL 5-MW, Real 2025) ===")
for sname, mlist in seasons_def.items():
    sub = df[df["month"].isin(mlist)]
    g_mean = sub["gujarat_P_wind_net_MW"].mean()
    g_cf = g_mean / 5.0 * 100.0
    g_gwh = sub["gujarat_P_wind_net_MW"].sum() / 1000.0
    t_mean = sub["tamilnadu_P_wind_net_MW"].mean()
    t_cf = t_mean / 5.0 * 100.0
    t_gwh = sub["tamilnadu_P_wind_net_MW"].sum() / 1000.0
    print(f"{sname:26s} | Guj: {g_mean:.2f} MW (CF {g_cf:.1f}%, {g_gwh:.2f} GWh) | TN: {t_mean:.2f} MW (CF {t_cf:.1f}%, {t_gwh:.2f} GWh)")

# Representative 15-day hourly windows (360 hours each) for crisp Power vs. Time plots
windows = [
    ("Summer (1–15 April 2025)", "2025-04-01", "2025-04-15 23:00:00"),
    ("Rainy / SW Monsoon (1–15 July 2025)", "2025-07-01", "2025-07-15 23:00:00"),
    ("Winter (1–15 January 2025)", "2025-01-01", "2025-01-15 23:00:00"),
]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.2), dpi=180, sharex=True, sharey=True)

for ax, (title, start_str, end_str) in zip(axes, windows):
    sub = df[(df["timestamp"] >= start_str) & (df["timestamp"] <= end_str)].copy()
    days = np.arange(len(sub)) / 24.0 + 1.0
    ax.plot(days, sub["gujarat_P_wind_net_MW"], color="#1f77b4", lw=1.5, label="Gujarat (Pipavav) — Net Wind Power")
    ax.plot(days, sub["tamilnadu_P_wind_net_MW"], color="#ff7f0e", lw=1.5, alpha=0.88, label="Tamil Nadu (Tuticorin) — Net Wind Power")
    ax.axhline(4.5, color="#555555", ls="--", lw=0.9, label="Net Rated Cap (4.5 MW)")
    ax.set_title(title, fontweight="bold", loc="left")
    ax.set_ylabel("Net Power (MW)")
    ax.set_ylim(-0.15, 4.9)
    ax.set_xlim(1, 16)

axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.85, ncol=3, fontsize=8.5)
axes[-1].set_xlabel("Day of Sample 15-Day Window")

fig.suptitle("Season-Wise Hourly Wind Power vs. Time (1 × NREL 5-MW, Real 2025 ERA5 Data)", fontsize=13, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(OUT_DIR / "milestone3_seasonal_wind_power.png", bbox_inches="tight")
plt.close()
print("Saved milestone3_seasonal_wind_power.png successfully.")