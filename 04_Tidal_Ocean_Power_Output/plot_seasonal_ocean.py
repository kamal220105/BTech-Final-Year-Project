"""
Season-Wise Ocean Power vs. Time Plots (Summer, Rainy/Monsoon, Winter)
----------------------------------------------------------------------
Uses 100% real 2025 hourly output from P_ocean_hourly_2025.csv.
Matches the exact 15-day seasonal windows used in Milestone 3:
  - Summer: 1-15 April 2025
  - Rainy / SW Monsoon: 1-15 July 2025
  - Winter: 1-15 January 2025 (prior to the Jan 29 - Feb 11 SST archive gap)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
df = pd.read_csv(OUT_DIR / "P_ocean_hourly_2025.csv")
df["timestamp"] = pd.to_datetime(df["timestamp_ist"])

seasons_def = {
    "Summer (Mar–May)": [3, 4, 5],
    "Rainy / Monsoon (Jun–Sep)": [6, 7, 8, 9],
    "Winter (Dec–Feb)": [12, 1, 2],
}

print("=== Seasonal Ocean Summary (Real 2025 Data, Valid Measured Hours Only) ===")
for sname, mlist in seasons_def.items():
    sub = df[df["month"].isin(mlist)]
    g_base_mwh = sub["gujarat_P_tidal_base_MW"].sum()
    g_low_mwh = sub["gujarat_P_tidal_lowcut_MW"].sum()
    g_low_kw = sub["gujarat_P_tidal_lowcut_MW"].mean() * 1000.0
    t_valid = sub["tamilnadu_P_otec_net_MW"].dropna()
    t_kw = t_valid.mean() * 1000.0
    t_cf = t_valid.mean() / 0.60 * 100.0
    t_mwh = t_valid.sum()
    print(
        f"{sname:26s} | Guj Tidal (0.5m/s): {g_low_kw:5.1f} kW avg ({g_low_mwh:5.1f} MWh; base {g_base_mwh:4.1f} MWh) "
        f"| TN OTEC: {t_kw:5.1f} kW avg (CF {t_cf:5.1f}%, {t_mwh:6.1f} MWh over {len(t_valid)}/{len(sub)} hrs)"
    )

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
    ax.plot(days, sub["tamilnadu_P_otec_net_MW"] * 1000, color="#d95f02", lw=1.8, label="Tamil Nadu OTEC — Net Power (kW)")
    ax.plot(days, sub["gujarat_P_tidal_lowcut_MW"] * 1000, color="#008080", lw=1.4, label="Gujarat Tidal Stream (0.5 m/s cut-in, kW)")
    ax.fill_between(days, 0, sub["gujarat_P_tidal_base_MW"] * 1000, color="#1f4e79", alpha=0.45, label="Gujarat Tidal Stream (AR1500 1.0 m/s cut-in, kW)")
    ax.axhline(600, color="#555555", ls="--", lw=0.9, label="OTEC Rated Net Cap (600 kW)")
    ax.set_title(title, fontweight="bold", loc="left")
    ax.set_ylabel("Net Ocean Power (kW)")
    ax.set_ylim(-15, 720)
    ax.set_xlim(1, 16)

axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, ncol=2, fontsize=8.5)
axes[-1].set_xlabel("Day of Sample 15-Day Window (Spring–Neap Lunar Cycle)")

fig.suptitle("Season-Wise Hourly Ocean Power vs. Time (Real 2025 Marine Data)", fontsize=13, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(OUT_DIR / "milestone4_seasonal_ocean_power.png", bbox_inches="tight")
plt.close()
print("Saved milestone4_seasonal_ocean_power.png successfully.")