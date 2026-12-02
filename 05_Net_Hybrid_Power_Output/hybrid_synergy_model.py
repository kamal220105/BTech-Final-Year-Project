"""
Milestone 5: Preliminary Hybrid Synergy Overlay & Integration Architecture (Sem 1 Cutoff)
-----------------------------------------------------------------------------------------
Uses 100% REAL 2025 hourly outputs from Milestones 3 & 4 (no synthetic imputation).

Inputs (in the same folder as this script):
  - P_wind_hourly_2025.csv
  - P_ocean_hourly_2025.csv

Outputs (direct handoff to Semester 2 / Project II):
  - combined_raw_generation_2025.csv
  - milestone5_seasonal_hybrid_overlay.png
  - milestone5_integration_schematic.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

df_w = pd.read_csv(OUT_DIR / "P_wind_hourly_2025.csv")
df_o = pd.read_csv(OUT_DIR / "P_ocean_hourly_2025.csv")

assert len(df_w) == len(df_o) == 8760, "Expected 8,760 hourly rows!"
assert (df_w["timestamp_ist"] == df_o["timestamp_ist"]).all(), "Timestamp mismatch!"

# Build unified handoff DataFrame for Semester 2
df = pd.DataFrame({
    "timestamp_ist": df_w["timestamp_ist"],
    "hour_of_year": df_w["hour_of_year"],
    "month": df_w["month"],
    "guj_P_wind_net_MW": df_w["gujarat_P_wind_net_MW"],
    "guj_P_tidal_lowcut_MW": df_o["gujarat_P_tidal_lowcut_MW"],
    "guj_P_hybrid_raw_MW": (df_w["gujarat_P_wind_net_MW"] + df_o["gujarat_P_tidal_lowcut_MW"]).round(4),
    "tn_P_wind_net_MW": df_w["tamilnadu_P_wind_net_MW"],
    "tn_P_otec_net_MW": df_o["tamilnadu_P_otec_net_MW"],
    "tn_P_hybrid_raw_MW": (df_w["tamilnadu_P_wind_net_MW"] + df_o["tamilnadu_P_otec_net_MW"]).round(4),
})
df.to_csv(OUT_DIR / "combined_raw_generation_2025.csv", index=False)


def print_synergy_report(label: str, w_col: str, o_col: str, h_col: str):
    valid = df[[w_col, o_col, h_col, "month"]].dropna()
    n = len(valid)
    w = valid[w_col].to_numpy()
    o = valid[o_col].to_numpy()
    h = valid[h_col].to_numpy()

    w_mwh, o_mwh, h_mwh = w.sum(), o.sum(), h.sum()
    w_mean, w_std = w.mean(), w.std()
    h_mean, h_std = h.mean(), h.std()
    w_cv, h_cv = w_std / w_mean, h_std / h_mean
    cv_drop_pct = (w_cv - h_cv) / w_cv * 100.0
    w_zero = int(np.sum(w == 0))
    h_zero = int(np.sum(h == 0))
    corr = float(np.corrcoef(w, o)[0, 1])

    print(f"=== {label} (Valid Overlapping Hours: {n}/8760) ===")
    print(f"  Wind-Only Energy: {w_mwh:,.1f} MWh | Ocean Energy: {o_mwh:,.1f} MWh | Hybrid Energy: {h_mwh:,.1f} MWh (+{o_mwh/w_mwh*100:.2f}%)")
    print(f"  Wind-Only Mean+/-SD: {w_mean:.3f} +/- {w_std:.3f} MW (CV={w_cv:.3f})")
    print(f"  Hybrid    Mean+/-SD: {h_mean:.3f} +/- {h_std:.3f} MW (CV={h_cv:.3f}) -> CV Reduction: -{cv_drop_pct:.1f}%")
    print(f"  Zero-Output Hours: Wind-Only={w_zero} ({w_zero/n*100:.1f}%) -> Hybrid={h_zero} ({h_zero/n*100:.1f}%)")
    print(f"  Wind-Ocean Pearson Correlation (r): {corr:+.3f}")

    # Seasonal CV & zero-hours check
    for sname, mlist in [("Summer (Mar-May)", [3, 4, 5]), ("Rainy (Jun-Sep)", [6, 7, 8, 9]), ("Winter (Dec-Feb)", [12, 1, 2])]:
        sub = valid[valid["month"].isin(mlist)]
        sw, sh = sub[w_col].to_numpy(), sub[h_col].to_numpy()
        sw_cv, sh_cv = sw.std() / sw.mean(), sh.std() / sh.mean()
        print(f"    {sname:16s}: Wind CV={sw_cv:.2f} (zeros={int((sw==0).sum()):3d}) -> Hybrid CV={sh_cv:.2f} (zeros={int((sh==0).sum()):3d})")


print_synergy_report("GUJARAT (1x NREL 5-MW + 1x AR1500 Low-Cut-In)", "guj_P_wind_net_MW", "guj_P_tidal_lowcut_MW", "guj_P_hybrid_raw_MW")
print()
print_synergy_report("TAMIL NADU (1x NREL 5-MW + 1x NIOT 0.6 MW Net OTEC)", "tn_P_wind_net_MW", "tn_P_otec_net_MW", "tn_P_hybrid_raw_MW")

# =============================================================================
# FIGURE 1: Season-Wise Wind-Only vs. Hybrid Overlay (3x2 grid)
# =============================================================================
df["timestamp"] = pd.to_datetime(df["timestamp_ist"])
windows = [
    ("Summer (1–15 April 2025)", "2025-04-01", "2025-04-15 23:00:00"),
    ("Rainy / SW Monsoon (1–15 July 2025)", "2025-07-01", "2025-07-15 23:00:00"),
    ("Winter (1–15 January 2025)", "2025-01-01", "2025-01-15 23:00:00"),
]

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(3, 2, figsize=(14, 9.2), dpi=180, sharex=True, sharey=True)

for row, (sname, s_start, s_end) in enumerate(windows):
    sub = df[(df["timestamp"] >= s_start) & (df["timestamp"] <= s_end)]
    days = np.arange(len(sub)) / 24.0 + 1.0

    # Left: Gujarat (Wind + Tidal Stream)
    axL = axes[row, 0]
    axL.fill_between(days, 0, sub["guj_P_tidal_lowcut_MW"], color="#008080", alpha=0.55, label="Tidal Stream Contribution")
    axL.plot(days, sub["guj_P_wind_net_MW"], color="#1f77b4", lw=1.2, ls="--", alpha=0.85, label="Wind-Only (Net)")
    axL.plot(days, sub["guj_P_hybrid_raw_MW"], color="#0b2e59", lw=1.5, label="Hybrid (Wind + Tidal)")
    axL.set_title(f"Gujarat — {sname}", fontweight="bold", loc="left")
    axL.set_ylabel("Power (MW)")
    axL.set_ylim(-0.1, 5.4)
    axL.set_xlim(1, 16)

    # Right: Tamil Nadu (Wind + OTEC)
    axR = axes[row, 1]
    axR.fill_between(days, 0, sub["tn_P_otec_net_MW"], color="#d95f02", alpha=0.35, label="OTEC Baseload Contribution")
    axR.plot(days, sub["tn_P_wind_net_MW"], color="#ff9f40", lw=1.2, ls="--", alpha=0.9, label="Wind-Only (Net)")
    axR.plot(days, sub["tn_P_hybrid_raw_MW"], color="#8c2d04", lw=1.6, label="Hybrid (Wind + OTEC)")
    axR.set_title(f"Tamil Nadu — {sname}", fontweight="bold", loc="left")

axes[0, 0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8)
axes[0, 1].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8)
axes[2, 0].set_xlabel("Day of Sample 15-Day Window")
axes[2, 1].set_xlabel("Day of Sample 15-Day Window")

fig.suptitle("Milestone 5: Season-Wise Wind-Only vs. Hybrid Power Overlay (Real 2025 Data)", fontsize=13, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.965])
plt.savefig(OUT_DIR / "milestone5_seasonal_hybrid_overlay.png", bbox_inches="tight")
plt.close()

# =============================================================================
# FIGURE 2: Conceptual 3-Viewpoint Hybrid Integration Schematic
# =============================================================================
fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=180)
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis("off")

def draw_box(x, y, w, h, title, body, fc, ec, title_color="#111111"):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        facecolor=fc, edgecolor=ec, linewidth=1.6
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=8.4, color="#222222", linespacing=1.35)

def draw_arrow(x1, y1, x2, y2, color="#333333"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=1.6))

# Title
ax.text(50, 59.5, "Conceptual Offshore Wind + Ocean Hybrid Integration Architecture", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#111111")
ax.text(50, 56.5, "Mechanical, Structural, and Electrical Viewpoints (Gujarat Fixed-Bottom & Tamil Nadu Floating)", ha="center", va="center", fontsize=9.5, color="#555555")

# Band headers
ax.text(17, 52.8, "1. MECHANICAL VIEWPOINT\n(Prime Movers & Conversion)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1f4e79")
ax.text(50, 52.8, "2. STRUCTURAL VIEWPOINT\n(Shared Offshore Support)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1b6b3a")
ax.text(83, 52.8, "3. ELECTRICAL VIEWPOINT\n(Coupling, Storage & Export)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#8c2d04")

# Column 1: Mechanical
draw_box(3, 35.5, 28, 13.5, "Offshore Wind Turbine",
         "NREL 5-MW (D = 126 m, Hub 90 m)\nVariable-speed, pitch-controlled\n3-stage gearbox + PMSG/DFIG\nIndependent aerodynamic rotor",
         "#e8f1fa", "#1f4e79", "#1f4e79")

draw_box(3, 19.5, 28, 13.0, "Gujarat: Tidal Stream Unit",
         "Atlantis AR1500 (1.5 MW, D = 18 m)\nSubmerged bidirectional rotor\nHydraulic/direct-drive nacelle\nShared offshore O&M vessel access",
         "#e0f4f4", "#006666", "#006666")

draw_box(3, 3.5, 28, 13.0, "Tamil Nadu: Closed-Cycle OTEC",
         "NIOT 1 MW Gross / 0.6 MW Net\nAmmonia Rankine cycle + axial turbine\nWarm (29°C) & Cold (7°C) pumps\n24/7 thermal baseload operation",
         "#fff0e0", "#b34d00", "#b34d00")

# Column 2: Structural
draw_box(36, 28.0, 28, 21.0, "Gujarat Fixed-Bottom Platform",
         "Depth: 10–20 m (Pipavav / GoK)\nMonopile or 4-leg Jacket structure\nCo-located wind tower + submerged\ntidal turbine mounting collar\n\nCoupled aero + hydrodynamic load\nShared seabed survey & scour guard",
         "#eaf7ee", "#1b6b3a", "#1b6b3a")

draw_box(36, 3.5, 28, 21.0, "Tamil Nadu Floating Platform",
         "Depth: ~1,000 m (Offshore Tuticorin)\nSemi-submersible / Spar barge\nWind turbine + OTEC power module\n1,000 m HDPE cold-water pipe (0.9m ID)\nacts as integrated mooring/ballast\nShared station-keeping & anchors",
         "#f2f9e8", "#4d7c0f", "#3f6212")

# Column 3: Electrical
draw_box(69, 35.5, 28, 13.5, "Power Electronics & Bus",
         "Individual AC-DC-AC / VFD converters\nDecouples wind & ocean frequencies\nCommon Medium-Voltage DC/AC Bus\nShared offshore step-up transformer",
         "#fdf2e9", "#8c2d04", "#8c2d04")

draw_box(69, 19.5, 28, 13.0, "Shared Subsea Export Cable",
         "Single armored subsea HVAC/HVDC\ncable to onshore substation\nAvoids duplicate trenching CAPEX\nHigher cable utilization factor",
         "#fdebd0", "#a04000", "#8c2d04")

draw_box(69, 3.5, 28, 13.0, "On-Grid vs. Stand-Alone Mode",
         "On-Grid: Direct coastal grid feed-in\nStand-Alone: Battery / Flow / H2\nEnergy Storage System (ESS) sized\nin Sem 2 to match coastal load",
         "#f4ecf7", "#6c3483", "#5b2c6f")

# Arrows connecting viewpoints
draw_arrow(31.6, 42.2, 35.4, 42.2, "#1f4e79")
draw_arrow(31.6, 38.0, 35.4, 17.0, "#1f4e79")
draw_arrow(31.6, 26.0, 35.4, 34.0, "#006666")
draw_arrow(31.6, 10.0, 35.4, 10.0, "#b34d00")

draw_arrow(64.6, 40.0, 68.4, 42.2, "#1b6b3a")
draw_arrow(64.6, 14.0, 68.4, 38.5, "#4d7c0f")

draw_arrow(83.0, 34.9, 83.0, 33.1, "#8c2d04")
draw_arrow(83.0, 18.9, 83.0, 17.1, "#6c3483")

plt.tight_layout()
plt.savefig(OUT_DIR / "milestone5_integration_schematic.png", bbox_inches="tight")
plt.close()
print("\nSaved combined_raw_generation_2025.csv, milestone5_seasonal_hybrid_overlay.png, and milestone5_integration_schematic.png.")