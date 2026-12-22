#!/usr/bin/env python3
"""
Campaign 3A: Live Planetary Defense Threat Monitor, Scout NEOCP Tracker & 3D Orbit Propagator.

Ingests live NASA/JPL CNEOS data across four official APIs:
  1. JPL Sentry Impact Risk API    — Active Earth Virtual Impactors (Palermo/Torino scale, IP, Mt energy)
  2. JPL Scout API (Live NEOCP)    — Brand-new unconfirmed NEOs discovered in the last 24-72 hours!
  3. JPL Close-Approach Data (CAD) — All Near-Earth Asteroids passing < 15 LD of Earth in 2026-2027
  4. JPL Small-Body Database (SBDB)— Full osculating Keplerian elements, arc lengths & Earth MOIDs

Performs exact Newton-Raphson Keplerian 3D heliocentric orbit propagation, flags short-arc
high-risk NEAs where archival precovery will maximally collapse orbit uncertainty, and produces
publication-grade inner Solar System orbital maps & close-approach risk dashboards.
"""

from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import PLANETARY_DEFENSE_DIR

OUT_DIR = PLANETARY_DEFENSE_DIR / "3a_nea_threat_tracker"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

AU_KM = 149_597_870.7
LD_AU = 384_400.0 / AU_KM  # 1 Lunar Distance in AU (~0.0025695 AU)
MU_SUN_AU3_D2 = 0.01720209895 ** 2  # Gaussian gravitational constant squared (AU^3 / day^2)
MT_TNT_J = 4.184e15


def solve_kepler_eccentric(M_rad: np.ndarray, e: float) -> np.ndarray:
    """Solve Kepler's equation M = E - e*sin(E) to machine precision via Newton-Raphson."""
    M = np.mod(M_rad, 2.0 * np.pi)
    E = M + e * np.sin(M) + 0.5 * (e ** 2) * np.sin(2.0 * M)
    for _ in range(12):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = f / np.maximum(fp, 1e-12)
        E -= dE
        if np.max(np.abs(dE)) < 1e-13:
            break
    return E


def kepler_to_heliocentric_xyz(
    a: float,
    e: float,
    inc_deg: float,
    om_deg: float,
    w_deg: float,
    ma_deg: float,
    epoch_jd: float,
    jd_array: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate osculating Keplerian orbit to 3D heliocentric ecliptic J2000 (X, Y, Z) in AU."""
    n = np.sqrt(MU_SUN_AU3_D2 / max(a ** 3, 1e-9))  # rad/day
    M = np.radians(ma_deg) + n * (jd_array - epoch_jd)
    E = solve_kepler_eccentric(M, e)
    cosE, sinE = np.cos(E), np.sin(E)
    sqrt1me2 = np.sqrt(max(1.0 - e * e, 0.0))
    # Orbital-plane coordinates
    x_orb = a * (cosE - e)
    y_orb = a * sqrt1me2 * sinE

    # Exact Euler rotation matrices Rz(-Om) * Rx(-i) * Rz(-w)
    cO, sO = np.cos(np.radians(om_deg)), np.sin(np.radians(om_deg))
    ci, si = np.cos(np.radians(inc_deg)), np.sin(np.radians(inc_deg))
    cw, sw = np.cos(np.radians(w_deg)), np.sin(np.radians(w_deg))

    Px = cO * cw - sO * sw * ci
    Py = sO * cw + cO * sw * ci
    Pz = sw * si
    Qx = -cO * sw - sO * cw * ci
    Qy = -sO * sw + cO * cw * ci
    Qz = cw * si

    X = Px * x_orb + Qx * y_orb
    Y = Py * x_orb + Qy * y_orb
    Z = Pz * x_orb + Qz * y_orb
    return X, Y, Z


def estimate_diameter_km(h_mag: float, albedo: float = 0.14) -> float:
    if not np.isfinite(h_mag):
        return np.nan
    return float((1329.0 / np.sqrt(albedo)) * (10.0 ** (-0.2 * h_mag)))


def estimate_impact_energy_mt(diam_km: float, v_imp_kms: float, rho: float = 2600.0) -> float:
    if not (np.isfinite(diam_km) and np.isfinite(v_imp_kms) and diam_km > 0):
        return np.nan
    r_m = 500.0 * diam_km
    mass_kg = (4.0 / 3.0) * np.pi * (r_m ** 3) * rho
    v_ms = v_imp_kms * 1000.0
    return float(0.5 * mass_kg * (v_ms ** 2) / MT_TNT_J)


def fetch_sentry() -> pd.DataFrame:
    print("Fetching live NASA/JPL Sentry Impact Risk table...")
    r = requests.get("https://ssd-api.jpl.nasa.gov/sentry.api", timeout=30)
    r.raise_for_status()
    data = r.json().get("data", [])
    rows = []
    for d in data:
        def _f(k):
            try:
                return float(d.get(k)) if d.get(k) not in (None, "") else np.nan
            except Exception:
                return np.nan
        diam = _f("diameter")
        h = _f("h")
        if not np.isfinite(diam):
            diam = estimate_diameter_km(h)
        v_inf = _f("v_inf")
        v_imp = float(np.hypot(v_inf, 11.186)) if np.isfinite(v_inf) else np.nan
        energy_mt = estimate_impact_energy_mt(diam, v_imp)
        rows.append({
            "des": str(d.get("des", "")),
            "fullname": str(d.get("fullname", "")).strip(),
            "ip": _f("ip"),
            "ps_cum": _f("ps_cum"),
            "ps_max": _f("ps_max"),
            "ts_max": int(float(d["ts_max"])) if d.get("ts_max") not in (None, "") else 0,
            "n_imp": int(float(d["n_imp"])) if d.get("n_imp") not in (None, "") else 0,
            "h_mag": h,
            "diameter_km": round(diam, 4) if np.isfinite(diam) else np.nan,
            "v_inf_kms": v_inf,
            "v_imp_kms": round(v_imp, 2) if np.isfinite(v_imp) else np.nan,
            "energy_mt": round(energy_mt, 2) if np.isfinite(energy_mt) else np.nan,
            "impact_range": str(d.get("range", "")),
            "last_obs": str(d.get("last_obs", "")),
        })
    df = pd.DataFrame(rows).sort_values("ps_cum", ascending=False).reset_index(drop=True)
    print(f"  Retrieved {len(df)} active Sentry Virtual Impactors (top PS_cum = {df['ps_cum'].max():.2f}, max TS = {df['ts_max'].max()}).")
    return df


def fetch_scout_live() -> pd.DataFrame:
    print("Fetching live NASA/JPL Scout unconfirmed NEOCP objects...")
    r = requests.get("https://ssd-api.jpl.nasa.gov/scout.api", timeout=25)
    r.raise_for_status()
    data = r.json().get("data", [])
    rows = []
    for d in data:
        def _f(k):
            try:
                return float(d.get(k)) if d.get(k) not in (None, "") else np.nan
            except Exception:
                return np.nan
        h = _f("H")
        rows.append({
            "objectName": str(d.get("objectName", "")),
            "neoScore": _f("neoScore"),
            "ieoScore": _f("ieoScore"),
            "phaScore": _f("phaScore"),
            "geocentricScore": _f("geocentricScore"),
            "tisserandScore": _f("tisserandScore"),
            "rating": _f("rating"),
            "H": h,
            "est_diam_m": round(estimate_diameter_km(h) * 1000.0, 1) if np.isfinite(h) else np.nan,
            "caDist_ld": _f("caDist"),
            "vInf_kms": _f("vInf"),
            "moid_au": _f("moid"),
            "ra_deg": _f("ra"),
            "dec_deg": _f("dec"),
            "Vmag": _f("Vmag"),
            "rate_arcsec_min": _f("rate"),
            "nObs": int(float(d["nObs"])) if d.get("nObs") not in (None, "") else 0,
            "arc_hr": _f("arc"),
            "unc_arcsec": _f("unc"),
            "lastRun": str(d.get("lastRun", "")),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["phaScore", "neoScore", "caDist_ld"], ascending=[False, False, True], na_position="last").reset_index(drop=True)
    print(f"  Retrieved {len(df)} LIVE unconfirmed NEOCP objects (high-NEO score >= 50: {(df['neoScore'] >= 50).sum() if not df.empty else 0}).")
    return df


def fetch_close_approaches() -> pd.DataFrame:
    print("Fetching NASA/JPL Close-Approach Data (< 15 LD, Dec 2026 – Dec 2027)...")
    params = {
        "dist-max": f"{15.0 * LD_AU:.5f}",
        "date-min": "2026-12-01",
        "date-max": "2027-12-31",
        "sort": "dist",
        "diameter": "true",
    }
    r = requests.get("https://ssd-api.jpl.nasa.gov/cad.api", params=params, timeout=30)
    r.raise_for_status()
    js = r.json()
    fields = js.get("fields", [])
    rows = js.get("data", [])
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=fields)
    for col in ("dist", "dist_min", "dist_max", "v_rel", "v_inf", "h", "diameter"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["dist_ld"] = (df["dist"] / LD_AU).round(3)
    df["dist_min_ld"] = (df["dist_min"] / LD_AU).round(3)
    df["est_diam_m"] = df.apply(
        lambda r: round(r["diameter"] * 1000.0, 1) if pd.notna(r.get("diameter")) else round(estimate_diameter_km(r["h"]) * 1000.0, 1),
        axis=1,
    )
    print(f"  Retrieved {len(df)} Earth close approaches < 15 LD ({(df['dist_ld'] < 1.0).sum()} INSIDE the Moon's orbit < 1 LD!).")
    return df


def fetch_sbdb_orbit(des: str) -> dict | None:
    """Fetch full Keplerian orbit, MOID, condition code, and observation arc from JPL SBDB."""
    try:
        r = requests.get("https://ssd-api.jpl.nasa.gov/sbdb.api", params={"sstr": des, "phys-par": "1"}, timeout=15)
        if r.status_code != 200:
            return None
        js = r.json()
        orb = js.get("orbit", {})
        elems = {el["name"]: float(el["value"]) for el in orb.get("elements", []) if el.get("value") is not None}
        if not all(k in elems for k in ("a", "e", "i", "om", "w", "ma")):
            return None
        obj = js.get("object", {})
        return {
            "des": des,
            "fullname": obj.get("fullname", des),
            "orbit_class": obj.get("orbit_class", {}).get("name", ""),
            "pha": bool(obj.get("pha", False)),
            "neo": bool(obj.get("neo", False)),
            "a_au": elems["a"],
            "e": elems["e"],
            "inc_deg": elems["i"],
            "om_deg": elems["om"],
            "w_deg": elems["w"],
            "ma_deg": elems["ma"],
            "epoch_jd": float(orb.get("epoch", 2461000.5)),
            "moid_au": float(orb["moid"]) if orb.get("moid") not in (None, "") else np.nan,
            "moid_ld": round(float(orb["moid"]) / LD_AU, 2) if orb.get("moid") not in (None, "") else np.nan,
            "condition_code": int(float(orb["condition_code"])) if orb.get("condition_code") not in (None, "") else -1,
            "data_arc_days": int(float(orb["data_arc"])) if orb.get("data_arc") not in (None, "") else 0,
            "n_obs_used": int(float(orb["n_obs_used"])) if orb.get("n_obs_used") not in (None, "") else 0,
            "first_obs": str(orb.get("first_obs", "")),
            "last_obs": str(orb.get("last_obs", "")),
        }
    except Exception:
        return None


def plot_solar_system_orbits(orbits_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 2-panel Inner Solar System Heliocentric Map (Top-Down XY + Side-View XZ) for key NEAs & Sentry impactors."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax_xy, ax_xz = axes

    # Planet reference circular/elliptic orbits
    th = np.linspace(0, 2 * np.pi, 400)
    for name, a_p, col, lw in [("Mercury", 0.387, "#aaaaaa", 0.8), ("Venus", 0.723, "#e0a96d", 1.1), ("Earth", 1.000, "#1f77b4", 2.2), ("Mars", 1.524, "#d62728", 1.2)]:
        ax_xy.plot(a_p * np.cos(th), a_p * np.sin(th), "-", color=col, lw=lw, label=f"{name} ({a_p:.2f} AU)")
        ax_xz.plot(a_p * np.cos(th), np.zeros_like(th), "-", color=col, lw=lw * 0.8, alpha=0.6)
    ax_xy.scatter([0], [0], s=140, color="#ffb300", edgecolors="black", zorder=10, label="Sun")
    ax_xz.scatter([0], [0], s=120, color="#ffb300", edgecolors="black", zorder=10)

    # Propagate top 10 highest-priority NEAs across 1 full orbital period each!
    jd_now = 2461396.5  # 2026-12-22
    palette = plt.cm.tab10(np.linspace(0, 1, 10))
    shown = orbits_df.head(10)
    for k, (_, r) in enumerate(shown.iterrows()):
        per_d = 365.2568983 * (r["a_au"] ** 1.5)
        jds = np.linspace(jd_now, jd_now + per_d, 360)
        X, Y, Z = kepler_to_heliocentric_xyz(r["a_au"], r["e"], r["inc_deg"], r["om_deg"], r["w_deg"], r["ma_deg"], r["epoch_jd"], jds)
        col = palette[k % 10]
        tag = f"{r['des']} (MOID={r['moid_ld']} LD, U={r['condition_code']})"
        ax_xy.plot(X, Y, "--", lw=1.35, color=col, alpha=0.85, label=tag)
        ax_xy.scatter([X[0]], [Y[0]], s=45, color=col, edgecolors="black", linewidths=0.6, zorder=8)
        ax_xz.plot(X, Z, "--", lw=1.2, color=col, alpha=0.80)
        ax_xz.scatter([X[0]], [Z[0]], s=38, color=col, edgecolors="black", linewidths=0.6, zorder=8)

    # Earth position at Dec 22, 2026 (winter solstice -> heliocentric longitude ~90 deg -> X~0, Y~+1)
    ax_xy.scatter([0.0], [1.0], s=110, marker="o", color="#0052cc", edgecolors="white", linewidths=1.2, zorder=11)
    ax_xy.annotate("Earth (Dec 2026)", (0.0, 1.0), fontsize=8.5, fontweight="bold", color="#0052cc", xytext=(6, 6), textcoords="offset points")

    ax_xy.set_xlim(-2.4, 2.4)
    ax_xy.set_ylim(-2.4, 2.4)
    ax_xy.set_aspect("equal")
    ax_xy.set_xlabel("Heliocentric Ecliptic X (AU)")
    ax_xy.set_ylabel("Heliocentric Ecliptic Y (AU)")
    ax_xy.set_title("Inner Solar System Top-Down Orbits (Top Sentry Impactors & Close-Approach NEAs)")
    ax_xy.legend(fontsize=7.2, loc="upper left", ncol=1, framealpha=0.92)
    ax_xy.grid(alpha=0.25)

    ax_xz.set_xlim(-2.4, 2.4)
    ax_xz.set_ylim(-1.2, 1.2)
    ax_xz.set_xlabel("Heliocentric Ecliptic X (AU)")
    ax_xz.set_ylabel("Ecliptic Height Z (AU)")
    ax_xz.set_title("Ecliptic Inclination Cross-Section (X–Z Plane)")
    ax_xz.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_risk_dashboard(sentry_df: pd.DataFrame, cad_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 2-panel Planetary Defense Dashboard: Sentry Impact Risk Matrix + Upcoming Close Approaches."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Left: Sentry Impact Probability vs Diameter (colored by Palermo Scale)
    ax0 = axes[0]
    s_ok = sentry_df[sentry_df["ip"].notna() & sentry_df["diameter_km"].notna() & (sentry_df["ip"] > 0)].copy()
    sc = ax0.scatter(
        s_ok["diameter_km"] * 1000.0,
        s_ok["ip"],
        c=s_ok["ps_cum"],
        cmap="inferno",
        s=np.clip(35 + 18 * (s_ok["ps_cum"] + 6), 18, 180),
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
    )
    plt.colorbar(sc, ax=ax0, label="Cumulative Palermo Scale (PS)")
    for _, r in s_ok.head(10).iterrows():
        ax0.annotate(r["des"], (r["diameter_km"] * 1000.0, r["ip"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    ax0.axvline(140.0, color="red", ls="--", lw=1.1, alpha=0.8, label="City/Regional PHA threshold (140 m)")
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlabel("Estimated Asteroid Diameter (meters)")
    ax0.set_ylabel("Cumulative Earth Impact Probability (IP)")
    ax0.set_title(f"NASA/JPL Sentry Active Impact Risk Matrix (n = {len(s_ok)} VIs)")
    ax0.legend(fontsize=8, loc="lower left")
    ax0.grid(True, which="both", alpha=0.25)

    # Right: Upcoming 2026-2027 Earth Close Approaches (< 15 LD)
    ax1 = axes[1]
    if not cad_df.empty:
        c_ok = cad_df[cad_df["dist_ld"].notna() & cad_df["est_diam_m"].notna()].copy()
        colors = np.where(c_ok["dist_ld"] < 1.0, "#d62728", np.where(c_ok["est_diam_m"] >= 140.0, "#ff7f0e", "#1f77b4"))
        ax1.scatter(c_ok["dist_ld"], c_ok["est_diam_m"], c=colors, s=45, alpha=0.85, edgecolors="black", linewidths=0.4)
        ax1.axvline(1.0, color="#d62728", ls="--", lw=1.4, label="Moon Orbit (1.0 LD)")
        ax1.axhline(140.0, color="#ff7f0e", ls=":", lw=1.3, label="PHA Size Threshold (140 m)")
        # Annotate closest and largest approaches
        hl = pd.concat([c_ok.nsmallest(5, "dist_ld"), c_ok.nlargest(5, "est_diam_m")]).drop_duplicates(subset=["des"])
        for _, r in hl.iterrows():
            ax1.annotate(f"{r['des']} ({str(r['cd'])[:11]})", (r["dist_ld"], r["est_diam_m"]), fontsize=7.2, xytext=(4, 3), textcoords="offset points")
        ax1.set_yscale("log")
        ax1.set_xlabel("Nominal Close-Approach Distance (Lunar Distances, LD)")
        ax1.set_ylabel("Estimated Asteroid Diameter (meters)")
        ax1.set_title(f"Upcoming Earth Close Approaches < 15 LD (Dec 2026 – Dec 2027, n={len(c_ok)})")
        ax1.legend(fontsize=8, loc="upper right")
        ax1.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("=== Campaign 3A: Live Planetary Defense Threat Monitor & 3D Orbit Propagator ===")
    sentry_df = fetch_sentry()
    scout_df = fetch_scout_live()
    cad_df = fetch_close_approaches()

    sentry_df.to_csv(OUT_DIR / "sentry_impact_risk.csv", index=False)
    scout_df.to_csv(OUT_DIR / "scout_live_neocp.csv", index=False)
    cad_df.to_csv(OUT_DIR / "close_approaches_2027.csv", index=False)

    # Fetch exact SBDB Keplerian orbits for top 30 highest-PS Sentry impactors + top 12 closest/largest 2027 flybys + famous benchmarks!
    des_list = list(dict.fromkeys(
        sentry_df["des"].head(32).tolist()
        + (cad_df.nsmallest(8, "dist_ld")["des"].tolist() if not cad_df.empty else [])
        + (cad_df.nlargest(6, "est_diam_m")["des"].tolist() if not cad_df.empty else [])
        + ["99942", "101955", "2024 YR4", "2023 DW"]
    ))
    print(f"Fetching exact JPL SBDB osculating Keplerian elements & arc lengths for {len(des_list)} priority objects...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        orb_list = [o for o in pool.map(fetch_sbdb_orbit, des_list) if o is not None]
    orbits_df = pd.DataFrame(orb_list)

    # Merge Sentry risk metrics onto orbits_df
    if not orbits_df.empty:
        orbits_df = orbits_df.merge(
            sentry_df[["des", "ip", "ps_cum", "ts_max", "h_mag", "diameter_km", "energy_mt", "impact_range"]],
            on="des",
            how="left",
        )
        orbits_df.to_csv(OUT_DIR / "priority_nea_orbits.csv", index=False)

        # Rank TOP PRECOVERY TARGETS: Sentry impactors OR PHAs with SHORT observation arcs (arc < 90 d OR U >= 5)!
        precov = orbits_df[
            (orbits_df["ip"].notna() | orbits_df["pha"])
            & ((orbits_df["data_arc_days"] <= 120) | (orbits_df["condition_code"] >= 5))
        ].sort_values(["ps_cum", "condition_code", "data_arc_days"], ascending=[False, False, True], na_position="last")
        precov.to_csv(OUT_DIR / "precovery_priority_targets.csv", index=False)

        print("\n--- TOP 10 SENTRY IMPACT RISK / SHORT-ARC PRECOVERY TARGETS ---")
        cols = ["des", "ps_cum", "ip", "diameter_km", "moid_ld", "condition_code", "data_arc_days", "first_obs", "last_obs"]
        print(precov.head(10)[cols].to_string(index=False))

        # Plot orbital map + risk dashboard
        plot_solar_system_orbits(orbits_df, PLOT_DIR / "solar_system_nea_orbits_map.png")
    plot_risk_dashboard(sentry_df, cad_df, PLOT_DIR / "close_approaches_and_risk_dashboard.png")

    summary = {
        "n_sentry_virtual_impactors": len(sentry_df),
        "n_scout_live_neocp": len(scout_df),
        "n_scout_high_neo_score_ge_75": int((scout_df["neoScore"] >= 75).sum()) if not scout_df.empty else 0,
        "n_close_approaches_lt_15ld_2027": len(cad_df),
        "n_sub_lunar_approaches_lt_1ld": int((cad_df["dist_ld"] < 1.0).sum()) if not cad_df.empty else 0,
        "n_orbits_propagated": len(orbits_df),
        "n_short_arc_precovery_targets": len(precov) if not orbits_df.empty else 0,
        "top_sentry": sentry_df.head(8)[["des", "ps_cum", "ts_max", "ip", "diameter_km", "energy_mt", "impact_range"]].to_dict("records"),
        "top_scout_neocp": scout_df.head(6)[["objectName", "neoScore", "phaScore", "H", "est_diam_m", "caDist_ld", "Vmag", "arc_hr"]].to_dict("records") if not scout_df.empty else [],
        "closest_2027_flybys": cad_df.head(8)[["des", "cd", "dist_ld", "v_rel", "est_diam_m"]].to_dict("records") if not cad_df.empty else [],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nCampaign 3A complete! Outputs written to:", OUT_DIR)


if __name__ == "__main__":
    main()
