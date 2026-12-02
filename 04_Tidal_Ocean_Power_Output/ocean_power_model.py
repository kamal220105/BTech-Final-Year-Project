"""
Milestone 4: Ocean Energy Power Model (Tidal Stream for Gujarat + OTEC for Tamil Nadu)
--------------------------------------------------------------------------------------
Uses 100% REAL 2025 hourly datasets from Milestone 2 (no synthetic filling of gaps).

Inputs (in the same folder as this script):
  - site_and_turbine_specs.json
  - gujarat_resource_hourly_REAL.csv
  - tamilnadu_resource_hourly_REAL.csv

Outputs (direct inputs to Milestones 5-8):
  - P_ocean_hourly_2025.csv
  - milestone4_ocean_analysis.png
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Automatically uses the folder where this script is located (works on your laptop with zero edits)
OUT_DIR = Path(__file__).resolve().parent

# 1. Load Milestone 1 specs
with open(OUT_DIR / "site_and_turbine_specs.json", "r") as f:
    specs = json.load(f)

tt = specs["conversion_units"]["AR1500_TIDAL"]
P_TIDAL_RATED = float(tt["rated_power_MW"])      # 1.5 MW
A_TIDAL = float(tt["swept_area_m2"])             # 254.47 m^2 (D = 18 m)
U_IN_BASE = float(tt["cut_in_current_speed_ms"]) # 1.0 m/s
CP_TIDAL = float(tt["power_coefficient_Cp"])     # 0.443
RHO_WATER = float(tt["seawater_density_kg_m3"])  # 1025.0 kg/m^3
ETA_TIDAL_DRIVE = 0.90                           # Drivetrain + electrical efficiency

otec = specs["conversion_units"]["NIOT_1MW_OTEC"]
P_OTEC_GROSS_DESIGN = float(otec["gross_power_MW"])        # 1.0 MW
DT_DESIGN = float(otec["design_warm_water_temp_C"]) - float(otec["design_cold_water_temp_C"])  # 22.0 C
PARASITIC_MW = P_OTEC_GROSS_DESIGN * float(otec["parasitic_loss_fraction"])                    # 0.40 MW


def tidal_stream_power_mw(u: np.ndarray, u_in: float = U_IN_BASE) -> np.ndarray:
    """
    Hourly net electrical power (MW) for a single horizontal-axis tidal stream turbine:
        P(t) = min(P_rated, 0.5 * rho_w * A * Cp * eta_drive * u(t)^3)  for u(t) >= u_in
        P(t) = 0                                                        for u(t) <  u_in
    """
    u = np.asarray(u, dtype=float)
    p_w = 0.5 * RHO_WATER * A_TIDAL * CP_TIDAL * ETA_TIDAL_DRIVE * (u ** 3)
    p_mw = np.where(u >= u_in, np.minimum(P_TIDAL_RATED, p_w / 1e6), 0.0)
    return p_mw


def otec_power_mw(delta_t: np.ndarray):
    """
    Hourly gross and net electrical power (MW) for NIOT 1 MW closed-cycle OTEC plant.
    Follows quadratic delta-T scaling capped at 1.0 MW generator rating:
        P_gross(t) = min(P_gross_design, P_gross_design * (delta_T(t) / delta_T_design)^2)
        P_net(t)   = max(0, P_gross(t) - P_parasitic)
    Preserves NaN for unmeasured hours (zero synthetic imputation).
    """
    dt = np.asarray(delta_t, dtype=float)
    p_gross = np.where(
        np.isnan(dt),
        np.nan,
        np.minimum(P_OTEC_GROSS_DESIGN, P_OTEC_GROSS_DESIGN * (dt / DT_DESIGN) ** 2),
    )
    p_net = np.where(np.isnan(dt), np.nan, np.maximum(0.0, p_gross - PARASITIC_MW))
    return p_gross, p_net


# 2. Load real 2025 hourly datasets
df_guj = pd.read_csv(OUT_DIR / "gujarat_resource_hourly_REAL.csv")
df_tn = pd.read_csv(OUT_DIR / "tamilnadu_resource_hourly_REAL.csv")

assert len(df_guj) == 8760 and len(df_tn) == 8760, "Expected 8,760 hourly rows!"

# 3. Compute Gujarat Tidal Stream Power (Baseline u_in=1.0 m/s & Low-Cut-In u_in=0.5 m/s)
guj_u = df_guj["tidal_velocity_ms"].to_numpy()
guj_p_tidal_base = tidal_stream_power_mw(guj_u, u_in=1.0)
guj_p_tidal_lowcut = tidal_stream_power_mw(guj_u, u_in=0.5)

# 4. Compute Tamil Nadu OTEC Power (strictly on valid measured delta_T hours) + Tidal Contrast
tn_dt = df_tn["delta_T_C"].to_numpy()
tn_p_otec_gross, tn_p_otec_net = otec_power_mw(tn_dt)
tn_p_tidal_contrast = tidal_stream_power_mw(df_tn["tidal_velocity_ms"].to_numpy(), u_in=1.0)

# 5. Save unified Milestone 4 output CSV
out_df = pd.DataFrame({
    "timestamp_ist": df_guj["timestamp_ist"],
    "hour_of_year": df_guj["hour_of_year"],
    "month": df_guj["month"],
    "gujarat_tidal_vel_ms": guj_u,
    "gujarat_P_tidal_base_MW": np.round(guj_p_tidal_base, 4),
    "gujarat_P_tidal_lowcut_MW": np.round(guj_p_tidal_lowcut, 4),
    "tamilnadu_delta_T_C": df_tn["delta_T_C"],
    "tamilnadu_P_otec_gross_MW": np.round(tn_p_otec_gross, 4),
    "tamilnadu_P_otec_net_MW": np.round(tn_p_otec_net, 4),
    "tamilnadu_P_tidal_contrast_MW": np.round(tn_p_tidal_contrast, 4),
})
out_df.to_csv(OUT_DIR / "P_ocean_hourly_2025.csv", index=False)

# 6. Print engineering KPIs
print("=== GUJARAT TIDAL STREAM (1 x AR1500 1.5 MW, Real 2025 Outer-Gulf Pipavav) ===")
for label, arr in [("Baseline (u_in = 1.0 m/s)", guj_p_tidal_base), ("Low-Cut-In (u_in = 0.5 m/s)", guj_p_tidal_lowcut)]:
    aep_mwh = float(np.sum(arr))
    cf = aep_mwh / (P_TIDAL_RATED * 8760.0) * 100.0
    active_hrs = int(np.sum(arr > 0))
    mean_p = float(np.mean(arr))
    std_p = float(np.std(arr))
    max_p = float(np.max(arr))
    print(f"  {label}: AEP={aep_mwh:,.1f} MWh/yr | CF={cf:.2f}% | Mean={mean_p:.4f} MW | Peak={max_p:.4f} MW | Active={active_hrs} hrs ({active_hrs/8760*100:.1f}%)")

print("\n=== TAMIL NADU OTEC (1 x NIOT 1 MW Gross / 0.6 MW Net, Real 2025 Tuticorin) ===")
valid_mask = ~np.isnan(tn_p_otec_net)
n_valid = int(np.sum(valid_mask))
otec_gross_mwh = float(np.nansum(tn_p_otec_gross))
otec_net_mwh = float(np.nansum(tn_p_otec_net))
otec_net_mean = float(np.nanmean(tn_p_otec_net))
otec_net_std = float(np.nanstd(tn_p_otec_net))
otec_net_min = float(np.nanmin(tn_p_otec_net))
otec_net_max = float(np.nanmax(tn_p_otec_net))
otec_cv = otec_net_std / otec_net_mean
otec_net_cf_valid = otec_net_mean / 0.60 * 100.0
print(f"  Valid Measured Hours: {n_valid}/8760 ({n_valid/8760*100:.1f}%)")
print(f"  Measured Energy: Gross={otec_gross_mwh:,.1f} MWh | Net={otec_net_mwh:,.1f} MWh")
print(f"  Net Power (Mean +/- SD): {otec_net_mean:.4f} +/- {otec_net_std:.4f} MW | CV={otec_cv:.3f} (ultra-steady baseload)")
print(f"  Net Power Min / Max: {otec_net_min:.4f} / {otec_net_max:.4f} MW | Net CF (vs 0.6 MW rated): {otec_net_cf_valid:.2f}%")
print(f"  Tamil Nadu Tidal Contrast (u_in=1.0 m/s): AEP={float(np.sum(tn_p_tidal_contrast)):.1f} MWh/yr")

# 7. Generate publication-ready 3-panel figure
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig = plt.figure(figsize=(13, 8.6), dpi=180)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.38, wspace=0.25)

# Panel A: 15-Day Spring-Neap Tidal Stream Power in Gujarat (Mar 1-15, 2025)
ax1 = fig.add_subplot(gs[0, 0])
mask_15d = (out_df["hour_of_year"] >= 1417) & (out_df["hour_of_year"] <= 1776)
days_15 = (out_df.loc[mask_15d, "hour_of_year"].to_numpy() - 1417) / 24.0 + 1.0
ax1.plot(days_15, out_df.loc[mask_15d, "gujarat_P_tidal_lowcut_MW"] * 1000, color="#008080", lw=1.3, label="Low-cut-in (0.5 m/s)")
ax1.fill_between(days_15, 0, out_df.loc[mask_15d, "gujarat_P_tidal_base_MW"] * 1000, color="#1f4e79", alpha=0.55, label="Baseline AR1500 (1.0 m/s)")
ax1.set_title("(a) Gujarat Tidal Stream Power (1–15 March 2025)", fontweight="bold")
ax1.set_xlabel("Day of March 2025 (Spring–Neap Lunar Cycle)")
ax1.set_ylabel("Net Tidal Power (kW)")
ax1.set_xlim(1, 16)
ax1.legend(loc="upper right", frameon=False, fontsize=8.5)

# Panel B: Full-Year Hourly Net OTEC Power in Tamil Nadu (2025)
ax2 = fig.add_subplot(gs[0, 1])
days_yr = out_df["hour_of_year"].to_numpy() / 24.0
ax2.plot(days_yr, out_df["tamilnadu_P_otec_net_MW"] * 1000, color="#d95f02", lw=1.1, label="Net OTEC Power (kW)")
ax2.axhline(600, color="#444444", ls="--", lw=1.0, label="Rated Net Cap (600 kW)")
ax2.axvspan(29, 42, color="#cccccc", alpha=0.45, label="Unmeasured SST Gap (312 hrs)")
ax2.set_title("(b) Tamil Nadu Net OTEC Baseload Output (2025)", fontweight="bold")
ax2.set_xlabel("Day of Year (2025)")
ax2.set_ylabel("Net OTEC Power (kW)")
ax2.set_xlim(0, 365)
ax2.set_ylim(0, 700)
ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.85, fontsize=8)

# Panel C: Monthly Ocean Energy Comparison (MWh/month)
ax3 = fig.add_subplot(gs[1, :])
month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
m_guj_base = out_df.groupby("month")["gujarat_P_tidal_base_MW"].sum().values
m_guj_low = out_df.groupby("month")["gujarat_P_tidal_lowcut_MW"].sum().values
m_tn_otec = out_df.groupby("month")["tamilnadu_P_otec_net_MW"].sum().values
x = np.arange(12)
w = 0.27
ax3.bar(x - w, m_guj_base, w, color="#1f4e79", label="Gujarat Tidal (AR1500, 1.0 m/s cut-in)")
ax3.bar(x, m_guj_low, w, color="#008080", label="Gujarat Tidal (Low-cut-in, 0.5 m/s)")
ax3.bar(x + w, m_tn_otec, w, color="#d95f02", label="Tamil Nadu OTEC (NIOT 0.6 MW Net)*")
ax3.set_title("(c) Monthly Net Ocean Energy Production (Real 2025 Data; *Jan/Feb OTEC reflects valid measured hours only)", fontweight="bold")
ax3.set_xlabel("Month (2025)")
ax3.set_ylabel("Net Ocean Energy (MWh / month)")
ax3.set_xticks(x)
ax3.set_xticklabels(month_labels)
ax3.set_ylim(0, 530)
ax3.legend(loc="upper right", frameon=False, ncol=3, fontsize=8.5)

fig.suptitle("Milestone 4: Ocean Energy Power Model Results (Real 2025 Marine Data)", fontsize=13, fontweight="bold", y=0.98)
plt.savefig(OUT_DIR / "milestone4_ocean_analysis.png", bbox_inches="tight")
plt.close()
print("\nSaved P_ocean_hourly_2025.csv and milestone4_ocean_analysis.png successfully.")